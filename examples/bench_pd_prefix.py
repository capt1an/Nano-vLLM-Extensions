"""Paired 1P+1D prefix cache benchmark. Run with python -m examples.bench_pd_prefix.

Each arm reuses the loaded model but starts with a fresh scheduler and KV
allocator after both workers drain. Requests are synthetic token IDs. Timing is
at the local router and engines, not an HTTP serving endpoint.
"""
import argparse
from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import random
import time
from time import perf_counter as now
import traceback

import numpy as np


ARMS = {'A': (False, False), 'B': (True, False), 'C': (False, True), 'D': (True, True)}
# Name, number of shared 256-token blocks out of 32, generated tokens.
CASES = (
    ('shared75', 24, 128), ('unique', 0, 128), ('shared50', 16, 128),
    ('shared9375', 30, 128), ('long_output', 24, 512), ('full', 32, 128),
    ('pressure', 24, 128),
)


@dataclass(frozen=True)
class Trial:
    case: str
    arm: str
    repeat: int
    seed: int
    requests: int
    length: int
    shared: int
    output: int
    documents: int
    rate: float  # 0 means burst

    @property
    def key(self):
        return f'{self.case}-r{self.repeat}-{self.arm}'

    @property
    def warmup(self):
        return self.documents if self.shared else 0

    def prepare_worker(self, config, rank, vocab):
        prompts, _, digest = workload(self, vocab)
        return replace(config, enable_prefix_caching=ARMS[self.arm][rank]), prompts, None, digest


def plan(args, capacity, rate):
    """Keep inputs and arrival offsets identical across arms in each repeat."""
    for repeat in range(1, args.rounds + 1):
        for i, (case, blocks, output) in enumerate(CASES):
            seed = args.seed + repeat * 100 + i
            shared = blocks * 256
            docs = 16
            count = args.requests if i == 0 else args.extra_requests
            if args.smoke:
                # Compact boundaries exercise zero, partial and full hits.
                shared = {0: 0, 16: 256, 24: 512, 30: 768, 32: 1024}[blocks]
                docs, output = 2, (8 if output == 512 else 3)
            if case == 'pressure':
                docs = math.ceil(1.5 * capacity * 256 / shared)
            arms = list(ARMS)
            random.Random(seed).shuffle(arms)
            for arm in arms:
                yield Trial(case, arm, repeat, seed, count, 1024 if args.smoke else 8192,
                            shared, output, docs, rate)


def workload(job, vocab_size):
    """First rows prime each document with an independent private suffix."""
    rng = np.random.default_rng(job.seed)
    high = min(vocab_size, 32000)
    prompts = rng.integers(1, high, (job.warmup + job.requests, job.length), dtype=np.int32)
    if job.shared:
        ids = rng.integers(job.documents, size=job.requests)
        prompts[job.warmup:, :job.shared] = prompts[ids, :job.shared]
    offsets = np.zeros(job.requests)
    if job.rate:
        intervals = rng.exponential(1 / job.rate, job.requests - 1)
        offsets[1:] = np.cumsum(intervals)
    digest = hashlib.sha256(prompts).hexdigest()
    return prompts, offsets, digest


def ensure_drained(engine):
    scheduler = engine.scheduler
    blocks = scheduler.block_manager
    if (not engine.is_finished() or scheduler.requests or scheduler.handoffs
            or blocks.reserved_block_ids or len(blocks.free_block_ids) != len(blocks.blocks)
            or engine.model_runner.connector.has_pending_work()):
        raise RuntimeError('Outstanding engine work or KV references at trial boundary')


def worker(pipe, rank, args):
    # Set the mask before importing CUDA, including extensions loaded by nanovllm.
    os.environ['CUDA_VISIBLE_DEVICES'] = args.devices[rank]
    engine = None
    try:
        import torch
        from nanovllm import LLM, SamplingParams
        from nanovllm.distributed.kv_transfer import PDConfig
        from nanovllm.engine.scheduler import Scheduler

        role = ('prefill', 'decode')[rank]
        port = args.port + rank
        # The single-turn A/B/C/D workload measures complete prompt blocks only.
        engine = LLM(args.model, pd_config=PDConfig(role, port=port, transfer_timeout=300,
                                                    enable_decode_history_caching=False),
                     distributed_init_method=f'tcp://127.0.0.1:{port + 100}',
                     max_model_len=4096 if args.smoke else 16384,
                     max_num_batched_tokens=1024 if args.smoke else 8192,
                     max_num_seqs=4 if args.smoke else 64,
                     kvcache_block_size=256, gpu_memory_utilization=args.memory,
                     enforce_eager=args.eager, enable_chunked_prefill=True,
                     enable_continuous_batching=True)
        cfg = engine.config
        connector = engine.model_runner.connector
        if args.smoke:
            cfg.num_kvcache_blocks = min(cfg.num_kvcache_blocks, 24)
        kv = engine.model_runner.kv_cache
        bytes_per_token = kv.numel() * kv.element_size() // (kv.shape[2] * kv.shape[3])
        pipe.send(('ready', dict(role=role, capacity=cfg.num_kvcache_blocks,
                                 vocab=cfg.hf_config.vocab_size, kv_bytes_per_token=bytes_per_token,
                                 dtype=str(kv.dtype), device=torch.cuda.get_device_name(0))))
        stats = {}
        active = {}
        decoding = []

        class TimedScheduler(Scheduler):
            def schedule(self):
                batch = super().schedule()
                stamp = now()
                if rank:
                    if args.smoke:
                        decoding[:] = [seq.request_id for seq in batch.seqs]
                    for task in batch.connector_metadata.loads:
                        stats[task.request_id].update(d_admit=stamp, d_hit=task.num_cached_tokens)
                else:
                    for seq in batch.seqs:
                        row = stats[seq.request_id]
                        row.setdefault('p_start', stamp)
                        row['computed'] += seq.num_scheduled_tokens
                return batch

            def update_connector_output(self, events):
                if rank:
                    for transfer in events.received:
                        stats[self.connector.pending[transfer]]['kv_ready'] = now()
                super().update_connector_output(events)

        class ReplayScheduler(TimedScheduler):
            def postprocess(self, output, token_ids):
                # The model and sampler still execute every step. Append the
                # fixed ID before the next forward computes its actual KV.
                for i, seq in enumerate(output.seqs):
                    token_ids[i] = answers[int(seq.request_id)][seq.num_completion_tokens]
                super().postprocess(output, token_ids)

        def observe(rid, event, size):
            row = stats[rid]
            row[event] = now()
            if event == 'read_submitted':
                row['read_bytes'] += size
                row['reads'] += 1

        if rank:
            connector.read_observer = observe
            if args.smoke:
                # Inspect tied / nearly tied BF16 logits only during diagnostics.
                # A CPU copy here would distort the timed runs.
                def observe_logits(module, inputs):
                    values, indices = inputs[0].topk(4, dim=-1)
                    for rid, ids, scores in zip(decoding, indices.tolist(), values.tolist()):
                        stats[rid].setdefault('top_logits', []).append(list(zip(ids, scores)))
                engine.model_runner.sampler.register_forward_pre_hook(observe_logits)
        drain = False
        while True:
            # Limit command consumption so new requests cannot starve GPU work.
            if engine.is_finished() and not drain:
                wait([pipe])
            for _ in range(64):
                if not pipe.poll():
                    break
                cmd, data = pipe.recv()
                if cmd == 'stop':
                    ensure_drained(engine)
                    engine.exit()
                    engine = None
                    pipe.send(('stopped', None))
                    return
                if cmd == 'prepare':
                    ensure_drained(engine)
                    if active or stats:
                        raise RuntimeError('Unreported requests')
                    job = data
                    engine.scheduler.shutdown()
                    cfg.pd_config, prompts, answers, digest = job.prepare_worker(
                        cfg.pd_config, rank, cfg.hf_config.vocab_size)
                    connector.config = cfg.pd_config
                    engine.scheduler = ReplayScheduler(cfg) if answers is not None else TimedScheduler(cfg)
                    torch.manual_seed(job.seed)
                    pipe.send(('prepared', digest))
                elif cmd == 'drain':
                    drain = True
                elif cmd == 'add':
                    index, remote = data
                    rid = str(index)
                    sp = SamplingParams(temperature=1e-6, ignore_eos=True,
                                        max_tokens=1 if index < job.warmup else job.output)
                    engine.add_request(prompts[index].tolist(), sp, request_id=rid, kv_transfer_params=remote)
                    if rank:
                        active[rid] = (engine.scheduler.requests[rid], [])
                        stats[rid] = dict(read_bytes=0, reads=0)
                    else:
                        stats[rid] = dict(computed=0)
                else:
                    raise ValueError(cmd)
            if not engine.is_finished():
                _, prefill, decode = engine.step()
                stamp = now()
                for rid, handoff in engine.get_kv_handoffs():
                    row = stats.pop(rid)
                    row.setdefault('p_start', stamp)
                    row['p_done'] = stamp
                    pipe.send(('handoff', (int(rid), handoff, row)))
                for rid, (seq, stamps) in list(active.items()):
                    if seq.num_completion_tokens == len(stamps):
                        continue
                    if seq.num_completion_tokens != len(stamps) + 1:
                        raise RuntimeError('Lost an output token timestamp')
                    stamps.append(stamp)
                    if len(stamps) == 1:
                        pipe.send(('first', int(rid)))
                    if seq.is_finished:
                        row = stats.pop(rid)
                        row.update(stamps=stamps, output_ids=seq.completion_token_ids)
                        pipe.send(('done', (int(rid), row)))
                        del active[rid]
                errors = engine.get_transfer_failures()
                if errors:
                    raise RuntimeError(errors)
                if not (prefill or decode):
                    time.sleep(0)  # yield to control threads only while polling
            if drain and engine.is_finished():
                ensure_drained(engine)
                pipe.send(('drained', None))
                drain = False
    except BaseException:
        pipe.send(('error', traceback.format_exc()))
    finally:
        if engine is not None:
            engine.exit()
        pipe.close()


def receive(pipe, expected=None, timeout=300):
    if not pipe.poll(timeout):
        raise TimeoutError(f'Waiting for {expected}')
    event, data = pipe.recv()
    if event == 'error':
        raise RuntimeError(data)
    if expected is not None and event != expected:
        raise RuntimeError(f'Expected {expected}, got {event}')
    return data if expected else (event, data)


def wave(pipes, job, offsets, warm=False, *, start_index=None):
    """Open loop. Workload construction and priming are outside the timer."""
    start = last_progress = now()
    rows = {}
    pending = 0
    sent = finished = 0
    base = 0 if warm else job.warmup
    if start_index is not None:
        base = start_index
    count = len(offsets)
    while finished < count:
        stamp = now()
        if stamp - last_progress > 360:
            raise TimeoutError(f'{job.key} stalled after {finished}/{count} requests')
        while sent < count and offsets[sent] <= stamp - start:
            idx = base + sent
            rows[idx] = dict(index=idx, scheduled=start+offsets[sent], submitted=now(),
                             pending_at_submit=pending)
            pipes[0].send(('add', (idx, None)))
            pending += 1
            sent += 1
        timeout = max(0, start + offsets[sent] - now()) if sent < count else 1.
        for pipe in wait(pipes, timeout=min(timeout, 1.)):
            event, data = receive(pipe)
            stamp = last_progress = now()
            if event == 'handoff':
                idx, handoff, stats = data
                rows[idx].update(stats, handoff=stamp)
                pipes[1].send(('add', (idx, handoff)))
            elif event == 'first':
                rows[data]['first'] = stamp
            elif event == 'done':
                idx, stats = data
                row = rows[idx]
                if 'done' in row or 'first' not in row:
                    raise RuntimeError(f'Invalid completion {idx}')
                row.update(stats, done=stamp)
                pending -= 1
                finished += 1
            else:
                raise RuntimeError(event)
        if not pending:
            last_progress = now()
    for pipe in pipes:
        pipe.send(('drain', None))
    for pipe in pipes:
        receive(pipe, 'drained')
    return list(rows.values())


def summarize(job, rows, bpt):
    if len(rows) != job.requests:
        raise RuntimeError(f'{job.key} incomplete')
    use_p, use_d = ARMS[job.arm]
    for r in rows:
        r['p_hit'] = job.length - r['computed']
        for side, enabled in (('p_hit', use_p), ('d_hit', use_d)):
            hit = r[side]
            if hit % 256 or not 0 <= hit <= job.shared or (not enabled and hit):
                raise RuntimeError(f'Invalid {side}={hit} for {job.key}')
        if (r['read_bytes'] != (job.length - r['d_hit']) * bpt
                or r['reads'] != int(r['d_hit'] < job.length)):
            raise RuntimeError(f'Incorrect NIXL payload for {job.key} request {r["index"]}')
        stamps = r['stamps']
        if len(stamps) != job.output or len(r['output_ids']) != job.output:
            raise RuntimeError(f'Wrong output length for {job.key}')
        r['ttft_ms'] = 1000 * (r['first'] - r['submitted'])
        r['tpot_ms'] = 1000 * (stamps[-1] - stamps[0]) / (job.output - 1)
        r['read_ms'] = (1000 * (r['read_finished'] - r['read_submitted'])
                        if r['reads'] else 0.)
        r['met_slo'] = r['ttft_ms'] <= 1000 and r['tpot_ms'] <= 50
    duration = max(r['done'] for r in rows) - min(r['submitted'] for r in rows)
    good = sum(r['met_slo'] for r in rows)
    result = dict(**asdict(job), seconds=duration, completed_rps=len(rows)/duration,
                  output_tok_s=job.output*len(rows)/duration, goodput_rps=good/duration,
                  slo_fraction=good/len(rows), reads=sum(r['reads'] for r in rows),
                  read_mib_per_req=sum(r['read_bytes'] for r in rows)/len(rows)/2**20,
                  p_hit_fraction=sum(r['p_hit'] for r in rows)/(job.length*len(rows)),
                  d_hit_fraction=sum(r['d_hit'] for r in rows)/(job.length*len(rows)),
                  computed_per_req=sum(r['computed'] for r in rows)/len(rows))
    metrics = {k: [r[k] for r in rows] for k in ('ttft_ms', 'tpot_ms', 'read_ms')}
    metrics['itl_ms'] = np.concatenate([np.diff(r['stamps']) for r in rows]) * 1000
    for metric, left, right in (
        ('late_ms', 'scheduled', 'submitted'), ('p_queue_ms', 'submitted', 'p_start'),
        ('prefill_ms', 'p_start', 'p_done'), ('d_queue_ms', 'handoff', 'd_admit'),
        ('acquire_ms', 'd_admit', 'acquired'), ('transfer_wait_ms', 'd_admit', 'kv_ready'),
        ('e2e_ms', 'submitted', 'done'),
    ):
        metrics[metric] = [1000 * (r[right] - r[left]) for r in rows]
    for name, values in metrics.items():
        for quantile, value in zip((50, 95, 99), np.percentile(values, (50, 95, 99))):
            result[f'{name}_p{quantile}'] = float(value)
    return result


def atomic_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def write_table(path, records):
    if not records:
        return
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def compare(records):
    """Only compare completed, paired trials. A negative 'drop' is a regression."""
    groups = {}
    for item in records:
        group = groups.setdefault((item['case'], item['repeat']), {})
        group[item['arm']] = item
    result = []
    for (case, repeat), group in groups.items():
        if 'D' not in group:
            continue
        d = group['D']
        for ref in 'BAC':
            if ref not in group:
                continue
            base = group[ref]
            if (base['workload_sha256'], base['rate']) != (d['workload_sha256'], d['rate']):
                raise ValueError('Cannot compare different workloads')
            item = dict(case=case, repeat=repeat, comparison=f'D vs {ref}')
            for metric in ('read_mib_per_req', 'ttft_ms_p95', 'tpot_ms_p95', 'e2e_ms_p95'):
                item[metric + '_drop_pct'] = 100*(1-d[metric]/base[metric]) if base[metric] else None
            item['goodput_rps_delta'] = d['goodput_rps'] - base['goodput_rps']
            result.append(item)
    return result


def measure(pipes, metadata, job, path):
    print(time.ctime(), 'Starting', job.key, job.requests, 'requests at', job.rate, 'req/s', flush=True)
    _, offsets, digest = workload(job, metadata['vocab'])
    for pipe in pipes:
        pipe.send(('prepare', job))
    for pipe in pipes:
        if receive(pipe, 'prepared') != digest:
            raise RuntimeError('Workers generated different workloads')
    if job.warmup:
        wave(pipes, job, np.zeros(job.warmup), warm=True)
    rows = wave(pipes, job, offsets)
    stats = summarize(job, rows, metadata['kv_bytes_per_token'])
    stats['workload_sha256'] = digest
    atomic_json(path, dict(summary=stats, rows=rows))
    print(time.ctime(), job.key, 'TTFT p95 %.2f ms, %.2f MiB/req, %.2f output tok/s' %
          (stats['ttft_ms_p95'], stats['read_mib_per_req'], stats['output_tok_s']), flush=True)
    return stats


@contextmanager
def engine_pair(args):
    root = Path(args.report)
    root.mkdir(parents=True, exist_ok=True)
    workers = []
    pipes = []
    context = mp.get_context('spawn')
    try:
        for rank in range(2):
            parent, child = context.Pipe()
            proc = context.Process(target=worker, args=(child, rank, args))
            proc.start()
            child.close()
            workers.append(proc)
            pipes.append(parent)
        meta = [receive(p, 'ready', timeout=600) for p in pipes]
        capacity = min(m['capacity'] for m in meta)
        if meta[0]['kv_bytes_per_token'] != meta[1]['kv_bytes_per_token']:
            raise RuntimeError('P/D KV layout mismatch')
        print('Workers ready', meta, flush=True)
        config = dict(options=vars(args), workers=meta)
        settings = root/'settings.json'
        if settings.exists() and json.loads(settings.read_text()) != config:
            raise ValueError('Existing report has different settings. Use a fresh report directory.')
        atomic_json(settings, config)
        yield pipes, meta, capacity
        for pipe, proc in reversed(list(zip(pipes, workers))):
            pipe.send(('stop', None))
            receive(pipe, 'stopped', timeout=90)
            proc.join(60)
            if proc.exitcode != 0:
                raise RuntimeError(f'Worker exit code {proc.exitcode}')
    finally:
        for proc in reversed(workers):
            if proc.is_alive():
                proc.terminate()
                proc.join(10)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
        for pipe in pipes:
            pipe.close()


def run(args):
    root = Path(args.report)
    trials = root / 'trials'
    trials.mkdir(parents=True, exist_ok=True)
    with engine_pair(args) as (pipes, meta, capacity):
        # Execute the complete control and data path before taking any measurements.
        sample = next(plan(args, capacity, 0))
        warm = replace(sample, case='init', arm='D', requests=3, documents=1, output=3, seed=0)
        measure(pipes, meta[0], warm, root/'init.json')
        rate = args.rate
        if not rate:
            # This is a throughput pilot, not a claim of SLO-compliant capacity.
            pilot = root/'calibration.json'
            if not pilot.exists():
                probes = []
                for arm in 'AB':
                    job = replace(sample, case='pilot', arm=arm, requests=4 if args.smoke else 32, seed=1)
                    probes.append(measure(pipes, meta[0], job, root/f'pilot-{arm}.json'))
                rate = round(.7 * min(p['completed_rps'] for p in probes), 4)
                atomic_json(pilot, dict(common_rate=rate, burst=probes))
            rate = json.loads(pilot.read_text())['common_rate']
        jobs = list(plan(args, capacity, rate))
        atomic_json(root/'plan.json', [asdict(j) for j in jobs])
        records = []
        for i, job in enumerate(jobs):
            result_path = trials/(job.key+'.json')
            if result_path.exists():
                stats = json.loads(result_path.read_text())['summary']
                if any(stats[k] != v for k, v in asdict(job).items()):
                    raise ValueError(f'Incompatible resume data for {job.key}')
            else:
                atomic_json(root/'progress.json', dict(completed=i, total=len(jobs), current=job.key))
                stats = measure(pipes, meta[0], job, result_path)
            records.append(stats)
            write_table(root/'summary.csv', records)
            write_table(root/'comparisons.csv', compare(records))
    atomic_json(root/'progress.json', dict(completed=len(jobs), total=len(jobs), current=None))
    print(time.ctime(), 'PASS', len(jobs), 'measured trials, clean shutdown', flush=True)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', help='Local Qwen3 model directory')
    parser.add_argument('--report', required=True, help='Directory for raw trials, progress and CSV reports')
    parser.add_argument('--devices', nargs=2, default=['6', '7'])
    parser.add_argument('--port', type=int, default=17630)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--requests', type=int, default=1000)
    parser.add_argument('--extra-requests', type=int, default=256)
    parser.add_argument('--seed', type=int, default=20261216)
    parser.add_argument('--rate', type=float, default=0, help='Poisson requests/s. Zero calibrates automatically')
    parser.add_argument('--memory', type=float, default=0.80)
    parser.add_argument('--eager', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Exercise all cases with short prompts and a small KV pool')
    args = parser.parse_args(argv)
    if args.smoke:
        args.rounds, args.requests, args.extra_requests, args.memory = 1, 4, 4, .055
    if (min(args.rounds, args.requests, args.extra_requests) < 1 or len(set(args.devices)) != 2
            or not 1 <= args.port <= 65434 or not 0 < args.memory < 1
            or not math.isfinite(args.rate) or args.rate < 0):
        parser.error('Invalid devices, counts, port, memory budget or request rate')
    return args


if __name__ == '__main__':
    run(arguments())
