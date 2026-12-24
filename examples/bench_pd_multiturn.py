"""Paired multi-turn history replay. Run python -m examples.bench_pd_multiturn MODEL --report DIR."""
import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np

from examples.bench_pd_prefix import atomic_json, engine_pair, receive, wave, write_table

ARMS = ('H0', 'H1', 'H2')
BLOCK = 256
USER = 64


@dataclass(frozen=True)
class Conversation:
    case: str
    arm: str
    repeat: int
    seed: int
    rate: float
    sessions: int = 128
    turns: int = 9
    output: int = 256
    warmup = 0

    @property
    def key(self):
        return f'{self.case}-r{self.repeat}-{self.arm}'

    def first_length(self, session):
        return 4096 + (97 * session + 64 * (self.repeat - 1)) % BLOCK

    def prepare_worker(self, config, rank, vocab):
        prompts, answers, _, _, digest = trajectory(self, vocab)
        cfg = replace(config, enable_prefix_caching=True,
                      enable_decode_history_caching=bool(rank and self.arm != 'H0'),
                      enable_partial_block_reuse=bool(rank and self.arm == 'H2'))
        return cfg, prompts, [a.tolist() for a in answers] if rank else None, digest


def trajectory(job, vocab):
    """Slice each conversation from one tape so the input contains every earlier answer verbatim."""
    rng = np.random.default_rng(job.seed)
    digest = hashlib.sha256()
    tapes = []
    for session in range(job.sessions):
        length = job.first_length(session) + job.turns * (job.output + USER) - USER
        tape = rng.integers(1, min(vocab, 32000), length, dtype=np.int32)
        tape[0] = session + 1
        digest.update(tape)
        tapes.append(tape)
    prompts, answers, sessions, offsets = [], [], [], []
    for turn in range(job.turns):
        order = rng.permutation(job.sessions)
        delay = np.zeros(job.sessions)
        if job.rate:
            delay[1:] = np.cumsum(rng.exponential(1 / job.rate, job.sessions - 1))
        offsets.append(delay)
        digest.update(order)
        digest.update(delay)
        for s in order.tolist():
            end = job.first_length(s) + turn * (job.output + USER)
            prompts.append(tapes[s][:end])
            answers.append(tapes[s][end:end + job.output])
            sessions.append(s)
    return prompts, answers, sessions, offsets, digest.hexdigest()


def expected(arm, prev_len, output):
    if prev_len == 0:
        return 0, 0
    p = prev_len // BLOCK * BLOCK
    valid = prev_len + output - 1
    return p, {'H0': p, 'H1': valid // BLOCK * BLOCK, 'H2': valid}[arm]


def validate(row, job, session, length, answer, bpt):
    turn = row['index'] // job.sessions
    prev = length - job.output - USER if turn else 0
    p, d = expected(job.arm, prev, job.output)
    if (row['computed'], row['d_hit'], row['reads'], row['read_bytes']) != (
            length - p, d, 1, (length - d) * bpt):
        raise ValueError(f'{job.key} session {session} turn {turn+1} wanted P/D hits {p}/{d}, '
                         f'got {length-row["computed"]}/{row["d_hit"]}, bytes={row["read_bytes"]}')
    stamps = row['stamps']
    if len(stamps) != job.output or row['output_ids'] != answer.tolist():
        raise ValueError(f'{job.key} replay mismatch at {row["index"]}')
    timeline = [row[k] for k in ('scheduled', 'submitted', 'p_start', 'p_done', 'handoff', 'd_admit',
                                   'acquired', 'read_submitted', 'read_finished', 'kv_ready')]
    if timeline + stamps + [row['done']] != sorted(timeline + stamps + [row['done']]):
        raise ValueError('Non-monotonic request events')
    row.update(session=session, turn=turn+1, length=length, p_hit=p,
               valid_tail=(prev + job.output - 1) % BLOCK if turn else 0,
               ttft_ms=(row['first'] - row['submitted']) * 1000,
               tpot_ms=(stamps[-1] - stamps[0]) * 1000 / (job.output - 1))
    row['met_slo'] = row['ttft_ms'] <= 1000 and row['tpot_ms'] <= 50


def metrics(rows):
    duration = 0
    for turn in sorted({r['turn'] for r in rows}):
        batch = [r for r in rows if r['turn'] == turn]
        duration += max(r['done'] for r in batch) - min(r['submitted'] for r in batch)
    return dict(count=len(rows), seconds=duration, rps=len(rows)/duration,
                ttft_p95=float(np.percentile([r['ttft_ms'] for r in rows], 95)),
                slo=sum(r['met_slo'] for r in rows)/len(rows),
                mib=sum(r['read_bytes'] for r in rows)/len(rows)/2**20)


def measure(job, pipes, meta, root):
    print(time.ctime(), 'Starting', job.key, job.rate, 'req/s', flush=True)
    prompts, answers, sessions, offsets, digest = trajectory(job, meta['vocab'])
    for pipe in pipes:
        pipe.send(('prepare', job))
    for pipe in pipes:
        if receive(pipe, 'prepared') != digest:
            raise ValueError('Different input, output or arrival schedule between workers')
    rows = []
    for turn, delay in enumerate(offsets):
        group = wave(pipes, job, delay, start_index=turn * job.sessions)
        for row in group:
            i = row['index']
            validate(row, job, sessions[i], len(prompts[i]), answers[i], meta['kv_bytes_per_token'])
            row['offset'] = float(delay[i % job.sessions])
        rows.extend(group)
        m = metrics(group)
        print(time.ctime(), job.key, 'turn', turn + 1, '%.2f MiB, p95 %.2f ms, %.2f req/s, SLO %.1f%%'
              % (m['mib'], m['ttft_p95'], m['rps'], m['slo'] * 100), flush=True)
        if job.case == 'main':
            atomic_json(root/'progress.json', dict(current=job.key, turn=turn + 1, count=len(rows)))
    follow = rows[job.sessions:]
    pending = [r['pending_at_submit'] for r in follow]
    summary = dict(**asdict(job), digest=digest, **metrics(follow),
                   pending_first=float(np.mean(pending[:len(pending)//2])),
                   pending_last=float(np.mean(pending[len(pending)//2:])))
    atomic_json(root/(job.key+'.json'), dict(summary=summary, rows=rows))
    return summary


def plan(seed, rate):
    order = list(ARMS)
    random.Random(seed).shuffle(order)
    for k in range(3):
        for arm in order[k:] + order[:k]:
            yield Conversation('main', arm, k+1, seed+100+k, rate)


def calibrate(pipes, meta, root):
    path = root/'calibration.json'
    if path.exists():
        return json.loads(path.read_text())['rate']
    burst = [measure(Conversation('burst', a, 1, 51, 0, 64, 2), pipes, meta, root) for a in ARMS]
    rate = round(.7 * min(r['rps'] for r in burst), 4)
    checks = []
    for attempt in range(1, 9):
        check = [measure(Conversation('probe', a, attempt, 52, rate, 64, 2), pipes, meta, root)
                 for a in ARMS]
        checks.append(check)
        # Outstanding requests include GPU execution. Check growth well beyond
        # the normal fill of the first half in addition to the latency SLO.
        if all(r['slo'] >= .95 and r['pending_last'] <= r['pending_first'] + 12 for r in check):
            atomic_json(path, dict(rate=rate, burst=burst, probes=checks))
            print(time.ctime(), 'Calibrated', rate, 'req/s', flush=True)
            return rate
        rate = round(rate * .8, 4)
    raise RuntimeError('Unable to find a stable common rate')


def run(args):
    root = Path(args.report)
    with engine_pair(args) as (pipes, meta, capacity):
        if capacity < 3584 or meta[0]['kv_bytes_per_token'] != 112 * 1024:
            raise RuntimeError('Main workload needs 3584 blocks on each engine and 112 KiB/token')
        for arm in ARMS:
            measure(Conversation('init', arm, 1, 50, 0, 4, 3), pipes, meta[0], root)
        rate = calibrate(pipes, meta[0], root)
        jobs = list(plan(args.seed, rate))
        atomic_json(root/'plan.json', [asdict(j) for j in jobs])
        records = []
        for job in jobs:
            path = root/(job.key+'.json')
            if path.exists():
                summary = json.loads(path.read_text())['summary']
                if any(summary[k] != v for k, v in asdict(job).items()):
                    raise ValueError(f'Invalid resume data for {job.key}')
            else:
                summary = measure(job, pipes, meta[0], root)
            records.append(summary)
            if len({r['digest'] for r in records if r['repeat'] == job.repeat}) > 1:
                raise ValueError('Unpaired trial inputs')
            write_table(root/'summary.csv', records)
            print(time.ctime(), 'Finished', len(records), 'of 9', job.key, summary, flush=True)
    atomic_json(root/'progress.json', dict(completed=len(records), current=None))
    print(time.ctime(), 'PASS', len(records), 'trials, clean shutdown')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('--report', required=True)
    parser.add_argument('--devices', nargs=2, default=['6', '7'])
    parser.add_argument('--port', type=int, default=17830)
    parser.add_argument('--seed', type=int, default=20261216)
    parser.set_defaults(smoke=False, eager=False, memory=.8)
    run(parser.parse_args())
