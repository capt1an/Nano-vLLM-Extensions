#!/usr/bin/env bash
# Run from a checkout with the PD dependencies installed.
set -euo pipefail
umask 077
mode=${1:-}
if [[ $mode != --check && $mode != --run ]]; then
    echo "Usage: $0 --check|--run MODEL --report DIR [bench_pd_prefix options]" >&2
    exit 2
fi
shift
root=$(cd "$(dirname "$0")/.." && pwd -P)
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} CUDA_DEVICE_ORDER=PCI_BUS_ID UCX_CUDA_IPC_CACHE=n
python=${PYTHON:-"$root/.venv/bin/python"}
if [[ ! -x $python && -z ${PYTHON:-} ]]; then python=python3; fi

if [[ $mode == --check ]]; then
    "$python" -B - "$@" <<'PY'
from pathlib import Path
import sys
from importlib.metadata import version
from examples.bench_pd_prefix import arguments, plan

args = arguments(sys.argv[1:])
from nanovllm.config import Config
from nanovllm.models.registry import get_model_class
from nixl._api import nixl_agent
cfg = Config(args.model, max_model_len=4096 if args.smoke else 16384)
if not any(Path(args.model).glob('*.safetensors')):
    raise FileNotFoundError('Expected local safetensors weights')
jobs = list(plan(args, 4096, args.rate))
print('Model', get_model_class(cfg.hf_config).__name__, cfg.hf_config.dtype)
print('Dependencies', {pkg: version(pkg) for pkg in ('torch', 'triton', 'flash-attn', 'nixl')})
print(len(jobs), 'trials,', sum(j.requests for j in jobs), 'requests. No inference started.')
PY
else
    exec "$python" -u -B -m examples.bench_pd_prefix "$@"
fi
