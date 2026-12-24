"""Benchmark invariants without loading CUDA or a checkpoint."""
from collections import Counter
from dataclasses import replace
import unittest

import numpy as np

from examples.bench_pd_multiturn import ARMS, Conversation, expected, plan, trajectory, validate
from nanovllm.distributed.kv_transfer import PDConfig


class MultiTurnBenchmarkTest(unittest.TestCase):
    def test_schedule_is_balanced(self):
        jobs = list(plan(123, 5))
        self.assertEqual(len(jobs), 9)
        self.assertEqual(sum(j.sessions * j.turns for j in jobs), 10368)
        for i in range(3):
            self.assertEqual(set(j.arm for j in jobs[i::3]), set(ARMS))
        for repeat in range(3):
            run = jobs[3*repeat:3*repeat+3]
            self.assertEqual(len({j.seed for j in run}), 1)
            self.assertEqual({j.arm for j in run}, set(ARMS))
            j = run[0]
            lengths = [j.first_length(s) + t * 320 for s in range(128) for t in range(8)]
            self.assertEqual(Counter((l + 255) % 256 for l in lengths),
                             Counter({i: 4 for i in range(256)}))
            for arm, mean in zip(ARMS, (447.5, 192.5, 65)):
                self.assertEqual(np.mean([l + 320 - expected(arm, l, 256)[1] for l in lengths]), mean)

    def test_replay_matches_history_and_config(self):
        job = Conversation('check', 'H0', 1, 42, 4, 8, 5)
        prompts, answers, ids, delays, digest = trajectory(job, 151936)
        previous = {}
        for p, y, s in zip(prompts, answers, ids):
            if s in previous:
                np.testing.assert_array_equal(p[:-64], previous[s])
            previous[s] = np.concatenate([p, y])
        self.assertEqual(len(previous), 8)
        self.assertTrue(all(np.all(np.diff(delay) > 0) for delay in delays))
        for arm in ARMS:
            for rank, role in enumerate(('prefill', 'decode')):
                cfg, _, replay, signature = replace(job, arm=arm).prepare_worker(PDConfig(role), rank, 151936)
                self.assertEqual(signature, digest)
                self.assertTrue(cfg.enable_prefix_caching)
                self.assertEqual(cfg.enable_decode_history_caching, bool(rank and arm != 'H0'))
                self.assertEqual(cfg.enable_partial_block_reuse, bool(rank and arm == 'H2'))
                self.assertEqual(replay, [a.tolist() for a in answers] if rank else None)

    def test_uncomputed_last_sample_and_aligned_case(self):
        self.assertEqual([expected(a, 4096, 256)[1] for a in ARMS], [4096, 4096, 4351])
        self.assertEqual([expected(a, 4097, 256)[1] for a in ARMS], [4096, 4352, 4352])
        self.assertTrue(all(expected(a, 0, 256) == (0, 0) for a in ARMS))

    def test_reject_corrupt_read_or_wrong_history(self):
        job = Conversation('check', 'H2', 1, 10, 0, 1, 2, 2)
        row = dict(index=1, scheduled=0, submitted=1, p_start=2, p_done=3, handoff=4,
                   d_admit=5, acquired=6, read_submitted=7, read_finished=8, kv_ready=9,
                   first=10, stamps=[10, 11], done=12, output_ids=[5, 6], reads=1,
                   computed=66, d_hit=4097, read_bytes=65*4)
        answer = np.array([5, 6])
        validate(row, job, 0, 4162, answer, 4)
        for change in [dict(read_bytes=66*4), dict(output_ids=[5, 7]), dict(d_hit=4098),
                       dict(reads=2), dict(computed=65)]:
            with self.assertRaises(ValueError):
                validate(dict(row, **change), job, 0, 4162, answer, 4)
