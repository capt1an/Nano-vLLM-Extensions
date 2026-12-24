import pickle
import os
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.distributed import (
    destroy_model_parallel,
    get_tensor_parallel_group,
    get_tensor_parallel_world_size,
    initialize_model_parallel,
)
from nanovllm.engine.sequence import Sequence, SchedulerOutput
from nanovllm.models.registry import get_model_class
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import Context, set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.world_size
        self.rank = rank
        self.event = event

        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", config.distributed_init_method, world_size=self.world_size, rank=rank)
        initialize_model_parallel(
            config.tensor_parallel_size,
            config.enable_expert_parallel,
        )
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        model_class = get_model_class(hf_config)
        self.model = model_class(hf_config)
        load_model(self.model, config.model)
        self.sampler = Sampler()
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)
        self.connector = None
        if config.pd_config is not None:
            from nanovllm.distributed.kv_transfer.nixl import NixlWorkerConnector
            self.connector = NixlWorkerConnector(config.pd_config, os.path.realpath(config.model))
            self.connector.register_kv_cache(self.kv_cache)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name=config.worker_shm_name, create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name=config.worker_shm_name)
                self.loop()

    def exit(self):
        if self.connector is not None:
            self.connector.shutdown()
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        destroy_model_parallel()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len, block_size=self.block_size) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        warmup_output = SchedulerOutput(
            seqs=seqs,
            num_prefill_seqs=len(seqs),
            num_prefill_tokens=sum(s.num_scheduled_tokens for s in seqs),
        )
        self.run(warmup_output)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        tp_size = get_tensor_parallel_world_size()
        num_kv_heads = hf_config.num_key_value_heads // tp_size
        head_dim = getattr(hf_config, "head_dim", None) or hf_config.hidden_size // hf_config.num_attention_heads
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        if tp_size > 1:
            # All TP workers receive the same physical block IDs from rank 0.
            capacity = torch.tensor(config.num_kvcache_blocks, device=self.rank, dtype=torch.int64)
            dist.all_reduce(capacity, op=dist.ReduceOp.MIN, group=get_tensor_parallel_group())
            config.num_kvcache_blocks = capacity.item()
        if config.num_kvcache_blocks <= 0:
            raise ValueError("Insufficient GPU memory for a KV cache block on every rank")
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks,
                                    self.block_size, num_kv_heads, head_dim,
                                    device=self.rank, dtype=hf_config.dtype)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_inputs(self, output: SchedulerOutput):
        """将 prefill seqs 和 decode seqs 拼成一条扁平输入，同时构建 Context。

        Token 布局（与 Context.slot_mapping / attention 层的分割点一致）：
        ┌─────────────────────────────────┬──────────────────────────┐
        │  prefill-seq-0 chunk  │ … │     │  decode-0  │  decode-1  │
        └─────────────────────────────────┴──────────────────────────┘
        ◄──────── num_prefill_tokens ─────►◄─── num_decode_seqs ─────►
        """
        input_ids: list[int] = []
        positions:  list[int] = []

        # ── prefill ──────────────────────────────────────────────────────────────
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = max_seqlen_k = 0
        prefill_slots: list[int] = []
        need_prefix_bt = False

        for seq in output.prefill_seqs:
            start    = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end      = start + seqlen_q
            seqlen_k = end                        # KV 可见长度 = 本 chunk 末尾

            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)

            if not seq.block_table:   # warmup，没有真实 KV cache
                continue
            if seqlen_k > seqlen_q:   # 有 prefix cache，需要 block_tables
                need_prefix_bt = True

            if seq.kv_transfer_params is not None and self.config.pd_config.enable_prefix_caching:
                # D replays one query for logits. Its final KV slot is already
                # valid whether the prompt ends on a block boundary or not.
                assert seqlen_q == 1 and end == seq.num_prompt_tokens
                prefill_slots.append(-1)
                continue

            start_block = start // self.block_size
            end_block   = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                prefill_slots.extend(range(slot_start, slot_end))

        # ── decode ───────────────────────────────────────────────────────────────
        decode_slots:  list[int] = []
        context_lens:  list[int] = []

        for seq in output.decode_seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            decode_slots.append(
                seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
            )

        # ── 组装 tensors ──────────────────────────────────────────────────────────
        def _cuda_i64(lst):
            return torch.tensor(lst, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        def _cuda_i32(lst):
            return torch.tensor(lst, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)

        ctx = Context(
            num_prefill_tokens = output.num_prefill_tokens,
            num_decode_seqs    = len(output.decode_seqs),
            # prefill
            cu_seqlens_q       = _cuda_i32(cu_seqlens_q) if output.has_prefill else None,
            cu_seqlens_k       = _cuda_i32(cu_seqlens_k) if output.has_prefill else None,
            max_seqlen_q       = max_seqlen_q,
            max_seqlen_k       = max_seqlen_k,
            prefill_block_tables = self.prepare_block_tables(output.prefill_seqs)
                                if need_prefix_bt else None,
            # decode
            context_lens       = _cuda_i32(context_lens) if output.has_decode else None,
            decode_block_tables = self.prepare_block_tables(output.decode_seqs)
                                if output.has_decode else None,
            # 共享：prefill slots 在前，decode slots 在后，与 token 布局对齐
            slot_mapping       = _cuda_i32(prefill_slots + decode_slots),
        )
        set_context(ctx)
        return _cuda_i64(input_ids), _cuda_i64(positions)


    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """is_prefill 参数消失，改从 Context 读取。"""
        context = get_context()
        # 只有纯 decode 的小 batch 才能走 CUDA Graph
        use_graph = (
            context.is_pure_decode
            and not self.enforce_eager
            and input_ids.size(0) <= self.graph_bs[-1]
        )
        if not use_graph:
            return self.model.compute_logits(self.model(input_ids, positions))

        bs = input_ids.size(0)
        graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
        gv    = self.graph_vars
        gv["input_ids"][:bs]   = input_ids
        gv["positions"][:bs]   = positions
        gv["slot_mapping"].fill_(-1)
        gv["slot_mapping"][:bs] = context.slot_mapping          # 纯 decode，全是 decode slots
        gv["context_lens"].zero_()
        gv["context_lens"][:bs] = context.context_lens
        gv["block_tables"][:bs, :context.decode_block_tables.size(1)] = context.decode_block_tables
        graph.replay()
        return self.model.compute_logits(gv["outputs"][:bs])


    def run(self, output: SchedulerOutput) -> list[int]:
        """替换原来的 run(seqs, is_prefill)。"""
        input_ids, positions = self.prepare_inputs(output)
        temperatures = self.prepare_sample(output.seqs) if self.rank == 0 else None
        logits   = self.run_model(input_ids, positions)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    def execute_step(self, output: SchedulerOutput):
        """Advance KV transfers even when there is no model batch."""
        from nanovllm.distributed.kv_transfer.metadata import ConnectorOutput
        if self.connector is None:
            return self.run(output) if output.seqs else [], ConnectorOutput()
        self.connector.bind_connector_metadata(output.connector_metadata)
        try:
            self.connector.start_load_kv()
            tokens = self.run(output) if output.seqs else []
            return tokens, self.connector.get_finished()
        finally:
            self.connector.clear_connector_metadata()
    
    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.full((max_bs,), -1, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [bs for bs in (1, 2, 4, 8) if bs < max_bs] + list(range(16, max_bs, 16)) + [max_bs]
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(Context(
                num_prefill_tokens=0,
                num_decode_seqs=bs,
                slot_mapping=slot_mapping[:bs],
                context_lens=context_lens[:bs],
                decode_block_tables=block_tables[:bs],
            ))
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
