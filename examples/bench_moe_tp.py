"""Benchmark a real tensor-parallel Qwen3 MoE block without a checkpoint.

Run with torchrun --standalone --nproc-per-node=2 examples/bench_moe_tp.py.
The same script can import an older checkout via PYTHONPATH.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
from transformers import Qwen3MoeConfig

from nanovllm.distributed import destroy_model_parallel, initialize_model_parallel
from nanovllm.models.qwen3_moe import Qwen3MoeSparseMoeBlock


def expert_reference(block, x):
    # Use the same BF16 routing decisions; evaluate each sharded MLP and
    # the weighted sum in FP32, independently of routing/packing kernels.
    probabilities = block.gate(x).float().softmax(-1)
    weights, selected = probabilities.topk(block.top_k, dim=-1)
    weights = (weights / weights.sum(-1, keepdim=True)).to(x.dtype)
    ref = torch.zeros_like(x, dtype=torch.float32)
    for e, expert in enumerate(block.experts.values()):
        rows, slots = torch.where(selected == e)
        if rows.numel():
            gate, up = F.linear(x[rows].float(), expert.gate_up_proj.weight.float()).chunk(2, -1)
            down = F.linear(F.silu(gate) * up, expert.down_proj.weight.float())
            ref.index_add_(0, rows, down * weights[rows, slots, None].float())
    dist.all_reduce(ref)
    return ref


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 8, 64, 256])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--cuda-graph", action="store_true", help="Time replay with static inputs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(*args.tokens, args.warmup, args.rounds, args.iterations) < 1:
        parser.error("token counts, warmup, rounds and iterations must be positive")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank, size = dist.get_rank(), dist.get_world_size()
    initialize_model_parallel(size, False)
    graph = None
    try:
        config = Qwen3MoeConfig(hidden_size=2048, moe_intermediate_size=768,
                                num_experts=128, num_experts_per_tok=8, norm_topk_prob=True)
        with torch.device(device):
            torch.set_default_dtype(torch.bfloat16)
            block = Qwen3MoeSparseMoeBlock(config).eval()
        # Identical router and inputs on all ranks. Expert weights differ by TP shard.
        generator = torch.Generator(device=device).manual_seed(42)
        block.gate.weight.normal_(std=0.02, generator=generator)
        generator.manual_seed(100 + rank)
        for expert in block.experts.values():
            expert.gate_up_proj.weight.normal_(std=0.02, generator=generator)
            expert.down_proj.weight.normal_(std=0.02, generator=generator)
        report = dict(gpu=torch.cuda.get_device_name(device), tp=size, dtype="bfloat16",
                      mode="cuda_graph" if args.cuda_graph else "eager",
                      torch=torch.__version__, triton=triton.__version__, nccl=torch.cuda.nccl.version(),
                      moe_source_sha256=hashlib.sha256(
                          Path(inspect.getfile(Qwen3MoeSparseMoeBlock)).read_bytes()).hexdigest(),
                      warmup=args.warmup, rounds=args.rounds, iterations=args.iterations, cases=[])
        torch.backends.cuda.matmul.allow_tf32 = False
        for tokens in args.tokens:
            generator.manual_seed(1000 + tokens)
            x = torch.randn(tokens, config.hidden_size, device=device, generator=generator)
            for _ in range(args.warmup):
                block(x)
            with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as collectives:
                output = block(x)
            expected = expert_reference(block, x)
            error = ((output.float() - expected).norm() / expected.norm()).item()
            if not error < 0.01:
                raise ValueError(f"BF16 relative L2 error exceeds 1%: {error}")
            if args.cuda_graph:
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = block(x)
                graph.replay()
                torch.testing.assert_close(captured, output)
            times = []
            for _ in range(args.rounds):
                dist.barrier()
                torch.cuda.synchronize()
                start = perf_counter()
                for _ in range(args.iterations):
                    if graph is None:
                        block(x)
                    else:
                        graph.replay()
                torch.cuda.synchronize()
                elapsed = (perf_counter() - start) * 1000 / args.iterations
                slowest = torch.tensor(elapsed, device=device, dtype=torch.float64)
                dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
                times.append(slowest.item())
            case = dict(tokens=tokens, all_reduces=collectives.call_count, relative_l2=error,
                        median_ms=median(times), rounds_ms=times)
            report["cases"].append(case)
            if rank == 0:
                print(json.dumps(case), flush=True)
            if graph is not None:
                graph.reset()
                graph = None
        if rank == 0 and args.output:
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        if graph is not None:
            graph.reset()
        destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
