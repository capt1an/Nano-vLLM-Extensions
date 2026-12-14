import pickle
import random
import unittest
from types import SimpleNamespace

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


def scheduler(block_size=4, blocks=16, budget=4, slots=4, continuous=True,
              chunked=True, bypasses=1):
    return Scheduler(SimpleNamespace(
        max_num_seqs=slots, max_num_batched_tokens=budget, eos=-1,
        kvcache_block_size=block_size, enable_continuous_batching=continuous,
        enable_chunked_prefill=chunked, num_kvcache_blocks=blocks, pd_config=None,
        max_model_len=blocks * block_size, max_kv_bypasses=bypasses,
    ))


def request(s, prompt, outputs):
    seq = Sequence(prompt, SamplingParams(max_tokens=outputs), block_size=s.block_size)
    s.add(seq)
    return seq


class SchedulerTest(unittest.TestCase):
    def test_chunking_disabled_defers_whole_prompt(self):
        for continuous in (False, True):
            s = scheduler(continuous=continuous, chunked=False)
            a = request(s, [1, 2, 3], 2)
            b = request(s, [4, 5, 6], 1)
            out = s.schedule()
            self.assertEqual(out.prefill_seqs, [a])
            self.assertFalse(b.block_table)
            s.postprocess(out, [7])
            out = s.schedule()
            self.assertEqual(out.prefill_seqs, [b])
            self.assertEqual(out.num_prefill_tokens, 3)

    def test_chunked_replay_crossing_original_prompt_boundary(self):
        for continuous in (False, True):
            for chunked in (False, True):
                with self.subTest(continuous=continuous, chunked=chunked):
                    s = scheduler(block_size=16, budget=3, continuous=continuous, chunked=chunked)
                    seq = request(s, [1, 2], 9)
                    for token in range(3, 9):
                        s.postprocess(s.schedule(), [token])
                    s.preempt(s.running.pop())
                    self.assertEqual(seq.token_ids, list(range(1, 9)))
                    for cached in (0, 3, 6):
                        out = s.schedule()
                        self.assertEqual(out.prefill_seqs, [seq])
                        self.assertEqual(seq.num_cached_tokens, cached)
                        worker = pickle.loads(pickle.dumps(seq))
                        self.assertEqual(worker.token_ids, seq.token_ids)
                        self.assertEqual(worker.block_size, 16)
                        s.postprocess(out, [9])
                        self.assertEqual(len(seq), 8 if cached < 6 else 9)
                    self.assertEqual(s.schedule().decode_seqs, [seq])

    def test_unchunked_oversized_cold_prompt_and_warm_prefix(self):
        for continuous in (False, True):
            s = scheduler(budget=4, continuous=continuous, chunked=False)
            request(s, [9] * 5, 1)
            first = request(s, [1] * 4, 1)
            warm = request(s, [1] * 4 + [2] * 3, 1)
            with self.assertRaisesRegex(ValueError, "uncached prompt"):
                s.schedule()
            self.assertEqual(list(s.waiting), [first, warm])
            s.postprocess(s.schedule(), [7])
            out = s.schedule()
            self.assertEqual(out.prefill_seqs, [warm])
            self.assertEqual(out.num_prefill_tokens, 3)

    def test_bounded_kv_bypass(self):
        for blocks, bypasses, expected in (
            (16, 0, [64, 64, 64]), (16, 1, [64, 1, 64]), (32, 1, [1, 1, 1]),
        ):
            s = scheduler(block_size=256, blocks=blocks, budget=4096, bypasses=bypasses)
            request(s, [1] * 1793, 64)
            s.postprocess(s.schedule(), [42])
            pending = [request(s, [token] * length, 1)
                       for token, length in ((2, 2560), (3, 64), (4, 64))]
            first = {}
            for step in range(1, 68):
                if s.is_finished():
                    break
                out = s.schedule()
                for seq in out.prefill_seqs:
                    first.setdefault(seq, step)
                s.postprocess(out, [42] * len(out))
            self.assertEqual([first[seq] for seq in pending], expected)
            self.assertTrue(s.is_finished())
            self.assertEqual(len(s.block_manager.free_block_ids), blocks)

    def test_pressure_replay_matches_physical_kv_and_token_budget(self):
        # Simulate KV writes by storing the actual token in each physical slot.
        # A stale/missing prefix read fails before sampling the next token.
        for continuous in (False, True):
            for chunked in (False, True):
                with self.subTest(continuous=continuous, chunked=chunked):
                    rng = random.Random(91)
                    s = scheduler(blocks=8, slots=5, budget=9, continuous=continuous, chunked=chunked)
                    requests = [request(s, [1, 2, 3, 4] + [i] * rng.randrange(1, 6), rng.randrange(3, 15))
                                for i in range(40)]
                    cache = [None] * 32
                    for _ in range(3000):
                        if s.is_finished():
                            break
                        out = s.schedule()
                        self.assertLessEqual(len(s.running), s.max_num_seqs)
                        self.assertLessEqual(sum(q.num_scheduled_tokens for q in out.seqs), 9)
                        self.assertEqual(len(set(out.seqs)), len(out))
                        samples = []
                        for seq in out.seqs:
                            start = seq.num_cached_tokens
                            if seq in out.decode_seqs:
                                self.assertEqual(start, len(seq) - 1)
                            end = start + seq.num_scheduled_tokens
                            self.assertLessEqual(end, len(seq))
                            for pos in range(end):
                                slot = seq.block_table[pos // 4] * 4 + pos % 4
                                if pos < start:
                                    self.assertEqual(cache[slot], seq[pos])
                                else:
                                    cache[slot] = seq[pos]
                            samples.append(seq[end - 1] + 1)
                        s.postprocess(out, samples)
                    self.assertTrue(s.is_finished())
                    self.assertEqual(len(s.block_manager.free_block_ids), 8)
                    for seq in requests:
                        last = seq.prompt_token_ids[-1]
                        self.assertEqual(seq.completion_token_ids, list(range(last + 1, last + 1 + seq.max_tokens)))

    def test_full_context_can_sample_once_without_allocating_an_extra_block(self):
        s = scheduler(blocks=1)
        with self.assertRaisesRegex(ValueError, "capacity"):
            request(s, [0] * 5, 1)
        seq = request(s, [0] * 4, 2)
        s.postprocess(s.schedule(), [7])
        self.assertEqual(seq.completion_token_ids, [7])
        self.assertTrue(s.is_finished())
