from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import SchedulerOutput, Sequence
from nanovllm.distributed.kv_transfer import KVTransferParams, PDConfig
from nanovllm.distributed.kv_transfer.metadata import prompt_digest
from nanovllm.distributed import initialize_model_parallel, destroy_model_parallel
from nanovllm.layers.attention import store_kvcache
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.models.qwen3 import Qwen3Attention
from nanovllm.utils.context import Context, get_context, set_context, reset_context


class DecodeProjection(torch.nn.Module):
    def forward(self, ids, positions):
        assert ids.numel() == get_context().num_decode_seqs
        return torch.stack((ids, positions), -1).float()

    def compute_logits(self, hidden):
        return hidden


def cache_capacity_worker(rank, rendezvous):
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', init_method=rendezvous, rank=rank, world_size=2)
    initialize_model_parallel(2)
    try:
        runner = object.__new__(ModelRunner)
        runner.block_size, runner.rank = 256, rank
        runner.config = SimpleNamespace(gpu_memory_utilization=1., hf_config=SimpleNamespace(
            hidden_size=8, num_attention_heads=2, num_key_value_heads=2, head_dim=4,
            num_hidden_layers=1, dtype=torch.float16))
        runner.model = torch.nn.Module()
        runner.model.k_cache = runner.model.v_cache = None
        stats = {"allocated_bytes.all.peak": 0, "allocated_bytes.all.current": 0}
        # One block is 4096 bytes per rank. Rank 0 could fit seven, rank 1 five.
        with (patch.object(torch.cuda, 'mem_get_info', return_value=((7 - 2 * rank) * 4096, 65536)),
              patch.object(torch.cuda, 'memory_stats', return_value=stats)):
            runner.allocate_kv_cache()
        assert runner.config.num_kvcache_blocks == 5
        assert runner.model.k_cache.shape == (5, 256, 1, 4)
        assert runner.model.v_cache.dtype == torch.float16
    finally:
        destroy_model_parallel()
        dist.destroy_process_group()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class RunnerTest(unittest.TestCase):
    def test_pd_replay_skips_shared_kv_writes_in_a_mixed_batch(self):
        self.addCleanup(reset_context)
        runner = object.__new__(ModelRunner)
        runner.block_size = 256
        runner.config = SimpleNamespace(pd_config=PDConfig('decode'))
        tokens = list(range(256))
        remote = KVTransferParams('x', 'p', 'request', 'localhost', 5600, (1,), 256, 256,
                                  prompt_digest(tokens))
        replay = Sequence(tokens, kv_transfer_params=remote, block_size=256)
        replay.block_table = [3]
        replay.num_cached_tokens = 255
        replay.num_scheduled_tokens = 1
        short = tokens[:73]
        remote_short = KVTransferParams('y', 'p', 'short', 'localhost', 5600, (2,), 73, 256,
                                        prompt_digest(short))
        tail = Sequence(short, kv_transfer_params=remote_short, block_size=256)
        tail.block_table = [4]
        tail.num_cached_tokens = 72
        tail.num_scheduled_tokens = 1
        decode = Sequence(tokens, block_size=256)
        decode.append_token(42)
        decode.num_cached_tokens = 256
        decode.block_table = [3, 5]
        decode.num_scheduled_tokens = 1
        ids, pos = runner.prepare_inputs(SchedulerOutput([replay, tail, decode], 2, 2))
        self.assertEqual(ids.tolist(), [255, 72, 42])
        self.assertEqual(pos.tolist(), [255, 72, 256])
        self.assertEqual(get_context().slot_mapping.tolist(), [-1, -1, 5 * 256])
        self.assertEqual(get_context().prefill_block_tables.tolist(), [[3], [4]])

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "Two CUDA devices required")
    def test_tp_allocates_the_smallest_rank_capacity(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(cache_capacity_worker, args=('file://' + directory + '/rendezvous',), nprocs=2)

    @torch.inference_mode()
    def test_fp32_norm_preserves_inputs_and_residual_sum(self):
        x = torch.randn(3, 32, device="cuda")
        residual = torch.randn_like(x)
        original = x.clone()
        total = original + residual
        layer = RMSNorm(32).cuda()
        torch.testing.assert_close(layer(x), F.rms_norm(original, (32,), eps=layer.eps))
        torch.testing.assert_close(x, original)
        normalized, new_residual = layer(x, residual)
        torch.testing.assert_close(normalized, F.rms_norm(total, (32,), eps=layer.eps))
        torch.testing.assert_close(new_residual, total)
        torch.testing.assert_close(x, original)

    @torch.inference_mode()
    def test_biased_qwen3_attention_matches_sdpa(self):
        from nanovllm.layers import linear
        self.addCleanup(reset_context)
        with (patch("nanovllm.models.qwen3.get_tensor_parallel_world_size", return_value=1),
              patch.object(linear, "get_tensor_parallel_world_size", return_value=1),
              patch.object(linear, "get_tensor_parallel_rank", return_value=0),
              patch.object(linear, "get_tensor_parallel_group", return_value=None),
              torch.device("cuda")):
            layer = Qwen3Attention(32, 4, 2, head_dim=16, qkv_bias=True, max_position=8).half()
            for p in layer.parameters():
                p.normal_(std=0.2)
            x = torch.randn(5, 32, dtype=torch.float16)
            cu = torch.tensor([0, len(x)], dtype=torch.int32)
            set_context(Context(num_prefill_tokens=len(x), cu_seqlens_q=cu, cu_seqlens_k=cu,
                                max_seqlen_q=len(x), max_seqlen_k=len(x)))
            # Position zero makes RoPE the identity, isolating projection bias
            # and per-head Q/K normalization from the rotary implementation.
            actual = layer(torch.zeros(len(x), dtype=torch.long), x)
            q, k, v = F.linear(x, layer.qkv_proj.weight, layer.qkv_proj.bias).split((64, 32, 32), -1)
            def heads(t, count):
                return t.view(len(x), count, 16).transpose(0, 1)
            q = F.rms_norm(heads(q, 4).float(), (16,), eps=layer.q_norm.eps).half() * layer.q_norm.weight
            k = F.rms_norm(heads(k, 2).float(), (16,), eps=layer.k_norm.eps).half() * layer.k_norm.weight
            attn = F.scaled_dot_product_attention(q.float(), k.float().repeat_interleave(2, 0),
                                                  heads(v, 2).float().repeat_interleave(2, 0), is_causal=True)
            expected = F.linear(attn.transpose(0, 1).reshape(len(x), 64).half(),
                                layer.o_proj.weight, layer.o_proj.bias)
            torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.003)

    def test_nonstandard_graph_batch_limits_and_replay(self):
        self.addCleanup(reset_context)
        runner = object.__new__(ModelRunner)
        runner.enforce_eager = False
        runner.block_size = 256
        runner.model = DecodeProjection()
        with torch.device("cuda"):
            for maximum in (3, 13, 18):
                runner.config = SimpleNamespace(max_num_seqs=maximum, max_model_len=512,
                                                hf_config=SimpleNamespace(hidden_size=2))
                runner.capture_cudagraph()
                self.assertEqual(runner.graph_bs[-1], maximum)
                self.assertEqual(len(runner.graphs), len(set(runner.graph_bs)))
                for size in (maximum - 1, maximum, maximum + 1):
                    ids = torch.arange(size)
                    positions = torch.arange(size) + 7
                    set_context(Context(num_decode_seqs=size, slot_mapping=ids.int(),
                                        context_lens=torch.ones_like(ids, dtype=torch.int32),
                                        decode_block_tables=torch.zeros(size, 1, dtype=torch.int32)))
                    torch.testing.assert_close(runner.run_model(ids, positions),
                                               torch.stack((ids, positions), -1).float())

    def test_ragged_kv_width_strided_sources_and_padding(self):
        with torch.device("cuda"):
            packed = torch.randn(4, 6, 64, dtype=torch.float16)
            k, v = packed.split(3, dim=1)
            cache = torch.zeros(2, 2, 256, 3, 64, dtype=torch.float16)
            slots = torch.tensor([257, -1, 1, 511], dtype=torch.int32)
            store_kvcache(k, v, cache[0], cache[1], slots)
            expected = torch.zeros_like(cache).flatten(1, 2)
            for row, slot in ((0, 257), (2, 1), (3, 511)):
                expected[0, slot] = k[row]
                expected[1, slot] = v[row]
            torch.testing.assert_close(cache.flatten(1, 2), expected, atol=0, rtol=0)
