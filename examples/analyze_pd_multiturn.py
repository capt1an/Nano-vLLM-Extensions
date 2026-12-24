"""Verify paired PD history trials, then pool raw follow-up requests across repeats."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from examples.bench_pd_multiturn import ARMS, Conversation, trajectory, validate
from examples.bench_pd_prefix import write_table


STAGES = {
    'arrival_lag': ('scheduled', 'submitted'),
    'p_queue': ('submitted', 'p_start'),
    'p_compute': ('p_start', 'p_done'),
    'handoff': ('p_done', 'handoff'),
    'd_queue': ('handoff', 'd_admit'),
    'kv_wait': ('d_admit', 'kv_ready'),
    'read_observed': ('read_submitted', 'read_finished'),
    'replay_and_delivery': ('kv_ready', 'first'),
    'e2e': ('submitted', 'done'),
}


def verify(data, job, meta):
    """Recreate the trace and check every stored request, including the cold wave."""
    rows = data['rows']
    prompts, answers, sessions, offsets, signature = trajectory(job, meta['vocab'])
    if signature != data['summary']['digest'] or len(rows) != len(prompts):
        raise ValueError(f'Workload mismatch in {job.key}')
    tails = Counter()
    for i, r in enumerate(rows):
        turn, idx = divmod(i, job.sessions)
        if (r['index'], r['turn'], r['session'], r['length'], r['offset']) != (
                i, turn+1, sessions[i], len(prompts[i]), offsets[turn][idx]):
            raise ValueError(f'Unexpected request in {job.key} at index {i}')
        elapsed = r['scheduled'] - rows[i - idx]['scheduled']
        if abs(elapsed - offsets[turn][idx]) > 1e-7:
            raise ValueError(f'Arrival schedule changed in {job.key}')
        validate(r, job, sessions[i], len(prompts[i]), answers[i], meta['kv_bytes_per_token'])
        r['repeat'] = job.repeat
        if turn:
            tails[r['valid_tail']] += 1
        for name, (a, b) in STAGES.items():
            r[name+'_ms'] = 1000 * (r[b] - r[a])
    if job.case == 'main' and tails != Counter({i: 4 for i in range(256)}):
        raise ValueError(f'Unbalanced offsets for {job.key}')
    return rows


def aggregate(rows, **labels):
    # Each wave is drained before the next one. Exclude time between waves.
    waves = defaultdict(list)
    session_bytes = Counter()
    for r in rows:
        waves[r['repeat'], r['turn']].append(r)
        session_bytes[r['repeat'], r['session']] += r['read_bytes']
    elapsed = sum(max(r['done'] for r in w) - min(r['submitted'] for r in w) for w in waves.values())
    n = len(rows)
    gib = sum(session_bytes.values()) / 2**30
    total = sum(r['length'] for r in rows)
    good = sum(r['met_slo'] for r in rows)
    result = dict(**labels, requests=n, seconds=elapsed, total_gib=gib, mib=gib*1024/n,
                  session_mib=gib*1024/len(session_bytes),
                  reads=sum(r['reads'] for r in rows),
                  p_tokens=sum(r['computed'] for r in rows)/n,
                  d_tokens=sum(r['d_hit'] for r in rows)/n,
                  d_hit_fraction=sum(r['d_hit'] for r in rows)/total,
                  rps=n/elapsed, output_tok_s=sum(len(r['output_ids']) for r in rows)/elapsed,
                  goodput_rps=good/elapsed, slo=good/n)
    for key in ['ttft', 'tpot', *STAGES, 'itl']:
        if key == 'itl':
            vals = np.concatenate([np.diff(r['stamps']) for r in rows]) * 1000
        else:
            vals = [r[key+'_ms'] for r in rows]
        result[key+'_mean'] = np.mean(vals)
        for q, v in zip((50, 95, 99), np.percentile(vals, (50, 95, 99))):
            result[f'{key}_p{q}'] = v
    return result


def paired(group, **labels):
    for opt, base in [('H2', 'H0'), ('H2', 'H1'), ('H1', 'H0')]:
        a, b = group[opt], group[base]
        item = dict(**labels, comparison=f'{opt} vs {base}')
        for key in ('mib', 'session_mib', 'ttft_mean', 'ttft_p50', 'ttft_p95', 'ttft_p99',
                    'kv_wait_mean', 'kv_wait_p95', 'tpot_p95', 'e2e_p95'):
            item[key+'_drop_pct'] = 100*(1 - a[key]/b[key])
            item[key+'_saved'] = b[key] - a[key]
        yield item


def analyze(root, partial=False):
    trials = root/'results'
    meta = json.loads((trials/'settings.json').read_text())['workers'][0]
    jobs = [Conversation(**j) for j in json.loads((trials/'plan.json').read_text())]
    if sorted((j.repeat, j.arm) for j in jobs) != [(k, a) for k in (1, 2, 3) for a in ARMS]:
        raise ValueError('Unexpected plan')
    groups = defaultdict(dict)
    for job in jobs:
        path = trials/(job.key+'.json')
        if not path.exists() and partial:
            continue
        data = json.loads(path.read_text())
        if any(data['summary'][k] != v for k, v in vars(job).items()):
            raise ValueError(f'Settings mismatch in {job.key}')
        groups[job.repeat][job.arm] = verify(data, job, meta)
    all_rows = defaultdict(list)
    trials_summary, comparison, pooled, turns = [], [], [], []
    for k, group in sorted(groups.items()):
        if len(group) != 3:
            continue
        results = {}
        for a in ARMS:
            rows = group[a]
            for r, control in zip(rows, group['H0']):
                if any(r[key] != control[key] for key in ('session', 'turn', 'offset', 'output_ids', 'computed')):
                    raise ValueError(f'Unpaired requests in repeat {k}')
            all_rows[a].extend(rows)
            results[a] = aggregate([r for r in rows if r['turn'] > 1], repeat=k, arm=a)
            trials_summary.append(results[a])
        comparison.extend(paired(results, repeat=k, scope='followup'))
    if not all_rows:
        raise ValueError('No complete paired repeat')
    for scope, select in [('followup', lambda r: r['turn'] > 1),
                          ('cold', lambda r: r['turn'] == 1), ('all', lambda r: True)]:
        results = {}
        for a in ARMS:
            rows = [r for r in all_rows[a] if select(r)]
            results[a] = aggregate(rows, scope=scope, arm=a)
            pooled.append(results[a])
        comparison.extend(paired(results, repeat='pooled', scope=scope))
    for t in range(1, 10):
        for a in ARMS:
            turns.append(aggregate([r for r in all_rows[a] if r['turn'] == t], turn=t, arm=a))
    folder = root/('interim' if partial else 'analysis')
    folder.mkdir(exist_ok=True)
    for name, records in [('trials', trials_summary), ('pooled', pooled),
                          ('paired', comparison), ('turns', turns)]:
        write_table(folder/(name+'.csv'), records)
    for r in pooled:
        print(r['scope'], r['arm'], r['requests'], '%.3f MiB, TTFT p50/p95 %.2f/%.2f ms, KV wait %.2f ms mean'
              % (r['mib'], r['ttft_p50'], r['ttft_p95'], r['kv_wait_mean']))
    for r in comparison:
        if r['scope'] == 'followup':
            print(r['repeat'], r['comparison'], 'TTFT p95 drop %+.2f%%' % r['ttft_p95_drop_pct'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path, help='Parent directory of results/')
    parser.add_argument('--partial', action='store_true', help='Summarize only fully paired repetitions')
    options = parser.parse_args()
    analyze(options.experiment, options.partial)
