<p align="center">
<img width="300" src="assets/logo.png">
</p>

# Nano-vLLM Extensions

Inference-engine experiments built on [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm).

* **Qwen3 MoE** supports tensor and expert parallelism, GPU routing, Triton grouped GEMM and CUDA Graph decode. On two H20-3e GPUs, the 8-token TP=2 MoE block went from 51 all-reduces to one. Median eager block time fell from 11.88 to 0.42 ms against this repository's original TP implementation. [Benchmark and reproduction](docs/moe-tp-h20.md)
* **Continuous batching and prefix caching** share a token budget between decode and chunked prefill. The KV allocator shares active and idle prefix blocks and evicts idle cached blocks in LRU order. Under KV pressure the waiting head may be bypassed by its immediate successor once per queue stay. Set `max_kv_bypasses=0` for FIFO admission.
* **Dense Qwen3 AWQ** runs single-GPU INT4 inference with packed weights and FP16 activations.
* **Prefill/decode disaggregation** reuses prefix blocks independently on both engines. The decoder also reuses partially filled history blocks and pulls missing KV directly into GPU memory over NIXL/UCX. [Prefix and multi-turn benchmarks](docs/pd-cache-2026-12-16.md) · [Earlier TP and PD comparison](docs/pd-performance-2026-09-11.md)

## Installation

From this checkout, install the pinned environment. The wheel below matches Linux x86-64, Python 3.12 and the PyTorch 2.8 CUDA 12 CXX11 ABI build used for verification. Standalone MoE benchmarks can run immediately after `uv sync`.

```bash
uv sync --frozen --python 3.12
uv pip install 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
.venv/bin/python -m unittest discover -s tests -v
```

## Model Download

To download a dense checkpoint for the example, run

```bash
.venv/bin/hf download Qwen/Qwen3-0.6B --local-dir ~/huggingface/Qwen3-0.6B
```

## Quick Start

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## Upstream laptop benchmark

The following figures are historical Nano-vLLM results on a laptop GPU. The H20 measurements for this fork are linked above.

**Test Configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Qwen3 AWQ inference

Dense Qwen3 AWQ checkpoints are detected from `quantization_config`. The initial
implementation supports AWQ GEMM INT4, group size 128, asymmetric zero points,
FP16 execution and a single GPU (`tensor_parallel_size=1`). TP/EP, quantized
attention bias and custom `modules_to_not_convert` lists are not supported.
Embedding and normalization checkpoint weights are converted to the execution
dtype; the tied LM head continues to share the embedding storage.

```bash
python -m examples.qwen3_awq /path/to/Qwen3-4B-AWQ --eager
# Enable CUDA Graph for decode:
python -m examples.qwen3_awq /path/to/Qwen3-4B-AWQ
python -m unittest discover -s tests -p test_awq.py -v
```

Weights remain packed in GPU memory. The Triton kernel unpacks and dequantizes
weight tiles during GEMM with FP32 accumulation; it does not retain a full FP16
copy of each linear weight. This first implementation prioritizes correctness,
with no tuned prefill/decode kernel selection. GPU tests compare against a
PyTorch dequantization reference and exercise CUDA Graph replay. The example
runs two short prompts; it is not a model-quality or performance benchmark.

## Prefill/decode disaggregation

Two independent `LLMEngine` instances each own a Scheduler, BlockManager and
ModelRunner. P schedules chunked prefill; D reserves local blocks and waits in
`WAITING_FOR_REMOTE_KVS` while other ready requests continue executing. Each
`SchedulerOutput` carries `ConnectorMetadata`; worker completion events return
to the scheduler even on steps with no model batch.

The worker connector uses **NIXL/UCX READ into registered GPU memory**. The HTTP
control channel carries only registrations, block mappings and acquire/release
messages. The example's process pipes carry requests, handoffs and outputs;
no KV tensors are copied through Python CPU buffers or the router.

Install the optional transport dependency in the existing inference environment:

```bash
uv sync --extra pd --inexact
python -m examples.qwen3_pd /path/to/Qwen3 --eager --check
# CUDA Graph decode:
python -m examples.qwen3_pd /path/to/Qwen3 --check
```

The existing CUDA/attention dependencies must also be available. This version
requires two local CUDA GPUs, TP=1, no EP, and the same model path, dtype, block
size and attention layout on both ends. Device arguments are physical indices
or GPU UUIDs; the launcher sets each process's mask before importing CUDA code.
`--port` defaults to 5600: P/D control ports are 5600/5601 and their independent
model rendezvous ports are 5700/5701. Ports must be unused. The control service
is intended for trusted local peers; it is not an authenticated public API.

A short arithmetic prompt and 256/257-token boundary prompts are submitted
concurrently. `--check` compares output token IDs against ordinary inference.
Different batch shapes can change reduced-precision logits, and near-zero
sampling temperature still samples tied logits: arbitrary prompts are not
promised bitwise-identical generation across schedules. The tensor test checks
exact KV values, untouched cached blocks and padding. The generation test creates
a temporary two-layer random Qwen3 locally and compares output token IDs and
logits with caching enabled and disabled. The two-turn check uses a local
checkpoint and verifies the reused KV and second-turn READ size. All three
checks use two visible GPUs.

```bash
UCX_CUDA_IPC_CACHE=n PYTHONPATH=. python tests/pd_tensor_smoke.py
UCX_CUDA_IPC_CACHE=n PYTHONPATH=. python tests/pd_prefix_smoke.py
UCX_CUDA_IPC_CACHE=n PYTHONPATH=. python tests/pd_decode_history_smoke.py /path/to/Qwen3
python -m unittest discover -s tests -v
```

### Engine API and ownership

Configure each engine using `PDConfig("prefill"/"decode", port=...)` in
`Config.pd_config`; `None` preserves ordinary inference. Engine IDs are generated
per config and must be distinct across engines/restarts. Configure separate
`distributed_init_method` and `worker_shm_name` values for colocated instances.

Use `add_request(..., request_id=..., kv_transfer_params=...)` and keep calling
`step()` independently on both engines. Read P's `get_kv_handoffs()` and pass the
original prompt, sampling parameters and handoff to D. Read D's normal step
outputs and both engines' `get_transfer_failures()`. `generate()` is disabled
for PD engines because a blocking single-engine call cannot route handoffs.
`examples/qwen3_pd.py` provides a minimal concurrent router, not an HTTP serving
API. `cancel_request(request_id)` supports queued, running and transferring work.

### Prefix caching in PD

`PDConfig.enable_prefix_caching` defaults to `True` on each engine. Set it to
`False` on both engines for full prompt computation and transfer on every request.
Both engines look up the longest contiguous prefix of complete prompt blocks
in their own KV pools. They can have different hit lengths after eviction.

* P computes the missing suffix and retains a reference to each prompt block
  until the handoff ends. An aligned full hit skips the forward pass.
* D pins its own hits and issues a NIXL READ for the remaining valid tokens.
  With 256-token blocks and two cached blocks, a 513-token prompt needs a
  one-token READ. A full hit still acquires and releases P's lease with zero
  KV bytes transferred.
* D publishes newly imported complete blocks only after successful transfer.
  It replays the last prompt token for logits, skipping writes to shared KV.
  D owns sampling, EOS handling and the completion length limit.

Each handoff includes a digest of the prompt token IDs. D checks the original
prompt against the digest before admission and verifies the handoff with P
before use. Legacy handoffs without a digest use private, full-prompt imports.

### Multi-turn decode history

Pass the exact previous prompt and answer token IDs followed by the new input.
D indexes complete blocks during decode and retains the valid part of the
last block on normal completion. A follow-up can reuse the matching tokens
in that block. D takes exclusive ownership of the tail before reading the
suffix or appending tokens. Concurrent branches can share full blocks and
fetch their own missing suffixes. Idle blocks are evicted in LRU order.

For example, with 256-token blocks, a 256-token prompt and a 256-token answer
leave 511 valid KV slots on D. The final sample has no KV. If the next input
adds eight tokens, P computes the previous answer and new input together
(264 tokens). With the history resident, D reads nine tokens, starting at
slot 255 of the second block. This requires no extra decode step or D-to-P
KV transfer. BF16 decode and batched prefill can produce slightly different
logits for the same history.

Both history options default to enabled and require `enable_prefix_caching`.
Set `enable_partial_block_reuse=False` on D to use only complete history
blocks. Set `enable_decode_history_caching=False` for prompt-only caching,
as in the single-turn A/B/C/D benchmark.

### Measured results

On two H20-3e GPUs with Qwen3-0.6B, adding D-side prefix caching to P-side
caching reduced average KV payload from 896 to 224 MiB per request and P95
TTFT from 241.4 to 214.5 ms for 8,192-token inputs with 75% shared prefixes.
In a separate nine-turn replay, retaining decode history reduced follow-up
payload by 85.5% relative to prompt-only caching on both engines. The
multi-turn runs showed no consistent P95 latency gain. See the
[workloads, results and reproduction commands](docs/pd-cache-2026-12-16.md).

### Admission and handoff

Admission reserves the remaining prompt capacity and, on D, the maximum
completion length. Future D blocks stay outside the current block table.
Oversized requests fail and temporarily unavailable capacity queues requests.
PD still runs without preemption.

A transfer has a unique `transfer_id`, separate from request and engine IDs.
`KVTransferParams` describes the full prompt. `KVLoadTask` adds destination
blocks and the locally cached token count.
`ConnectorMetadata` contains only newly submitted commands. Worker handles and
in-flight records survive per-step metadata clearing. `ConnectorOutput` carries
terminal events. Sequence pickle remains a compact TP execution snapshot, not
a complete scheduler checkpoint or the cross-engine request protocol.

### Failure and shutdown behavior

P publishes KV only after producer writes complete. A consumer acquires one
read lease, imports the remote registration, reads the mapped valid token
regions, and confirms release after its memory accesses stop. P frees retained
blocks only after that release. Unclaimed handoffs expire after
`PDConfig.transfer_timeout` (default 60 seconds). **Claimed blocks never expire
merely because time passed**: a dead peer or lost release confirmation retains
P blocks and requires coordinated peer shutdown/restart. This initial protocol
chooses retention over recycling memory that may still be read.

D reports cancellation/failure only after NIXL confirms its handle is released.
Active transfers which cannot be cancelled retain their blocks. Stop D before P
so acknowledgements can finish; worker shutdown raises if remote accesses remain
rather than unregistering active memory. This is not a crash-recovery protocol.
Both caches are local to their engines. The router does not query other
engines for cached blocks.

With the default UCX configuration on H20-3e (NIXL 0.10.1 / nixl-cu12 1.4.1),
the tensor smoke and 320-transfer reuse tests pass, then UCX emits
`cuDevicePrimaryCtxGetState ... error code 4` during process teardown.
Setting `UCX_CUDA_IPC_CACHE=n` for both workers disables the remote IPC handle
cache. Both tests then exited cleanly. The PD cache benchmarks used this
setting. Reduced-precision inference can also produce a TorchDynamo
recompilation-limit diagnostic.
