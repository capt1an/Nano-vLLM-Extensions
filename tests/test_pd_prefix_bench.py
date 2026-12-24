"""Check the production workload matrix without starting the benchmark."""
from dataclasses import replace
import unittest

import numpy as np

from examples.bench_pd_prefix import ARMS, Trial, arguments, compare, plan, summarize, workload


class PrefixBenchmarkTest(unittest.TestCase):
    def test_full_matrix(self):
        cfg = arguments(['model', '--report', 'test'])
        jobs = list(plan(cfg, 3200, 2))
        self.assertEqual(len(jobs), 7*4*3)
        self.assertEqual(len({j.key for j in jobs}), len(jobs))
        self.assertEqual(sum(j.requests for j in jobs), 30432)
        for j in jobs:
            self.assertEqual(j.shared % 256, 0)
            self.assertEqual(j.length, 8192)
            self.assertLessEqual(j.length+j.output, 16384)
            if j.case == 'pressure':
                self.assertGreaterEqual(j.documents * j.shared, 1.5 * 3200 * 256)
            if j.case == 'shared75':
                self.assertEqual((j.shared, j.documents, j.requests), (6144, 16, 1000))

    def test_paired_arrivals_and_content(self):
        job = Trial('short', 'A', 1, 123, 10, 1024, 768, 3, 4, 4.5)
        prompts, offsets, digest = workload(job, 151936)
        self.assertEqual(offsets[0], 0)
        self.assertTrue((np.diff(offsets) > 0).all())
        self.assertEqual(len(set(map(bytes, prompts[:, :768]))), 4)
        self.assertEqual(len(set(map(bytes, prompts[:, 768:]))), len(prompts))
        for arm in ARMS:
            other, times, check = workload(replace(job, arm=arm), 151936)
            self.assertEqual(check, digest)
            np.testing.assert_array_equal(other, prompts)
            np.testing.assert_array_equal(times, offsets)
        self.assertNotEqual(workload(replace(job, seed=124), 151936)[2], digest)

    def test_counter_checks_and_comparisons(self):
        job = Trial('shared75', 'D', 1, 123, 1, 8192, 6144, 2, 1, 1)
        row = dict(index=1, scheduled=1., submitted=1., p_start=1.01, p_done=1.02,
                   handoff=1.03, d_admit=1.04, acquired=1.05, read_submitted=1.06,
                   read_finished=1.07, kv_ready=1.08, first=1.09, stamps=[1.088,1.095],
                   output_ids=[3, 4], done=1.1, computed=2048, d_hit=6144,
                   reads=1, read_bytes=224*2**20)
        bpt = 112 * 1024
        d = summarize(job, [row], bpt)
        self.assertEqual(d['read_mib_per_req'], 224)
        self.assertAlmostEqual(d['ttft_ms_p95'], 90.)
        self.assertAlmostEqual(d['read_ms_p95'], 10.)
        with self.assertRaisesRegex(RuntimeError, 'payload'):
            summarize(job, [dict(row, read_bytes=0)], bpt)
        b = summarize(replace(job, arm='B'), [dict(row, d_hit=0, read_bytes=896*2**20)], bpt)
        b['workload_sha256'] = d['workload_sha256'] = 'equal'
        self.assertEqual(compare([d, b])[0]['read_mib_per_req_drop_pct'], 75.)
        with self.assertRaisesRegex(ValueError, 'different workloads'):
            compare([d, dict(b, workload_sha256='other')])
