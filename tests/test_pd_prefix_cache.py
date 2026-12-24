"""CPU checks for independent P/D prefix ownership and suffix transfers."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from nanovllm.distributed.kv_transfer import ConnectorOutput, KVLoadTask, KVTransferFailure, PDConfig
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams


def scheduler(role, blocks=12, enabled=True, history=True, partial=True):
    return Scheduler(SimpleNamespace(
        max_num_seqs=4, max_num_batched_tokens=3, eos=99, max_model_len=48,
        kvcache_block_size=4, num_kvcache_blocks=blocks,
        enable_continuous_batching=True, enable_chunked_prefill=True,
        pd_config=PDConfig(role, enable_prefix_caching=enabled, enable_decode_history_caching=history,
                           enable_partial_block_reuse=partial),
    ))


def request(tokens, remote=None):
    return Sequence(tokens, SamplingParams(max_tokens=2), block_size=4, kv_transfer_params=remote)


class PDPrefixTest(unittest.TestCase):
    def prefill(self, p, tokens):
        seq = request(tokens)
        p.add(seq)
        computed = 0
        for _ in range(len(tokens) + 1):
            batch = p.schedule()
            computed += batch.num_prefill_tokens
            p.postprocess(batch, [7] * len(batch.seqs))
            if p.handoffs:
                rid, handoff = p.handoffs.popleft()
                self.assertEqual(rid, seq.request_id)
                if computed:
                    batch = p.schedule()
                self.assertFalse(batch.seqs)
                self.assertEqual(batch.connector_metadata.sends, [handoff])
                return handoff, computed
        self.fail('Prefill did not finish')

    def test_each_engine_uses_its_own_prefix(self):
        for cache_p, cache_d in ((True, True), (True, False), (False, True), (False, False)):
            with self.subTest(cache_p=cache_p, cache_d=cache_d):
                p, d = scheduler('prefill', enabled=cache_p), scheduler('decode', enabled=cache_d)
                prefix = list(range(8))
                for tokens, hit in ((prefix + [8], 0), (prefix + [9], 8), (prefix, 8),
                                    (prefix[:4] + [77] + prefix[5:], 4), ([41] + prefix[1:], 0)):
                    remote, computed = self.prefill(p, tokens)
                    self.assertEqual(computed, len(tokens) - (hit if cache_p else 0))
                    seq = request(tokens, remote)
                    d.add(seq)
                    batch = d.schedule()
                    self.assertFalse(batch.seqs)
                    task, = batch.connector_metadata.loads
                    self.assertEqual(task.num_cached_tokens, hit if cache_d else 0)
                    self.assertEqual(task.num_transfer_tokens, len(tokens) - task.num_cached_tokens)
                    self.assertEqual(seq.status, SequenceStatus.WAITING_FOR_REMOTE_KVS)
                    self.assertFalse(d.schedule().seqs)
                    p.update_connector_output(ConnectorOutput(sent={remote.transfer_id}))
                    d.update_connector_output(ConnectorOutput(received={remote.transfer_id}))
                    self.assertEqual(seq.num_cached_tokens, len(tokens) - 1)
                    batch = d.schedule()
                    self.assertEqual(batch.num_prefill_tokens, 1)
                    d.postprocess(batch, [7])
                    d.postprocess(d.schedule(), [8])
                    self.assertEqual(seq.completion_token_ids, [7, 8])
                    self.assertTrue(p.is_finished() and d.is_finished())

    def test_prefill_full_hits_hold_independent_leases_without_free_blocks(self):
        p = scheduler('prefill', blocks=2)
        tokens = list(range(8))
        a, _ = self.prefill(p, tokens)
        b, computed = self.prefill(p, tokens)
        self.assertEqual(computed, 0)
        self.assertNotEqual(a.transfer_id, b.transfer_id)
        self.assertEqual(a.remote_block_ids, b.remote_block_ids)
        self.assertEqual([b.ref_count for b in p.block_manager.blocks], [2, 2])
        p.cancel_request(b.remote_request_id)
        self.assertEqual(p.schedule().connector_metadata.cancels, {b.transfer_id})
        p.update_connector_output(ConnectorOutput(cancelled={b.transfer_id}))
        self.assertEqual([b.ref_count for b in p.block_manager.blocks], [1, 1])
        p.update_connector_output(ConnectorOutput(sent={a.transfer_id}))
        self.assertEqual(len(p.block_manager.free_block_ids), 2)
        # Force LRU eviction of the suffix, leaving a one-block hit.
        other, _ = self.prefill(p, [20] * 4)
        p.update_connector_output(ConnectorOutput(sent={other.transfer_id}))
        _, computed = self.prefill(p, tokens)
        self.assertEqual(computed, 4)

    def test_incomplete_or_failed_reads_cannot_publish_blocks(self):
        p, d = scheduler('prefill'), scheduler('decode')
        tokens = list(range(8))
        a, _ = self.prefill(p, tokens)
        b, _ = self.prefill(p, tokens)
        d.add(request(tokens, a))
        d.add(request(tokens, b))
        first, second = d.schedule().connector_metadata.loads
        self.assertEqual([first.num_cached_tokens, second.num_cached_tokens], [0, 0])
        self.assertTrue(set(first.local_block_ids).isdisjoint(second.local_block_ids))
        d.cancel_request(first.request_id)
        d.update_connector_output(ConnectorOutput(
            received={a.transfer_id}, failures=[KVTransferFailure(b.transfer_id, 'failed')]))
        self.assertFalse(d.block_manager.hash_to_block_ids)
        self.assertEqual(len(d.block_manager.free_block_ids), 12)

    def complete_turn(self, p, d, tokens, samples):
        remote, computed = self.prefill(p, tokens)
        seq = Sequence(tokens, SamplingParams(max_tokens=len(samples)), block_size=4,
                       kv_transfer_params=remote)
        d.add(seq)
        task, = d.schedule().connector_metadata.loads
        d.update_connector_output(ConnectorOutput(received={remote.transfer_id}))
        p.update_connector_output(ConnectorOutput(sent={remote.transfer_id}))
        for token in samples:
            d.postprocess(d.schedule(), [token])
        self.assertTrue(d.is_finished())
        self.assertEqual(seq.completion_token_ids, samples)
        self.assertEqual(len(d.block_manager.free_block_ids), len(d.block_manager.blocks))
        return task, computed

    def test_next_turn_reuses_only_computed_history(self):
        for partial in (False, True):
            for prompt, output in ((1, 1), (1, 3), (4, 4), (4, 5), (4, 9), (3, 2), (5, 4), (7, 7)):
                with self.subTest(prompt=prompt, output=output, partial=partial):
                    p, d = scheduler('prefill'), scheduler('decode', partial=partial)
                    tokens, samples = list(range(prompt)), list(range(10, 10 + output))
                    self.complete_turn(p, d, tokens, samples)
                    followup = tokens + samples + [30, 31]
                    task, computed = self.complete_turn(p, d, followup, [40, 41])
                    self.assertEqual(computed, len(followup) - prompt // 4 * 4)
                    valid = prompt + output - 1
                    expected = valid if partial else valid // 4 * 4
                    self.assertEqual(task.num_cached_tokens, expected)
                    self.assertEqual(task.num_transfer_tokens, len(followup) - expected)

    def test_divergent_tail_promotes_to_full_and_shorter_prompt_can_skip_read(self):
        p, d = scheduler('prefill'), scheduler('decode')
        tokens = list(range(5))
        self.complete_turn(p, d, tokens, [5, 6, 7])
        # Diverge after two slots of the second block, then fill it by READ.
        branch = tokens + [5, 16, 17]
        task, _ = self.complete_turn(p, d, branch, [18, 19, 20])
        self.assertEqual(task.num_cached_tokens, 6)
        # A shortened prompt ends within a previously valid tail.
        shorter = branch + [18]
        task, _ = self.complete_turn(p, d, shorter, [91, 92])
        self.assertEqual(task.num_transfer_tokens, 0)
        task, _ = self.complete_turn(p, d, branch + [18, 19, 20], [30])
        self.assertEqual(task.num_cached_tokens, 9)

    def test_tail_has_one_writer_and_failed_or_cancelled_read_discards_it(self):
        p, d = scheduler('prefill'), scheduler('decode')
        tokens = list(range(5))
        self.complete_turn(p, d, tokens, [5, 6])
        bm = d.block_manager
        tail, = next(iter(bm.partial_block_ids.values()))
        for last in (20, 21):
            branch = tokens + [5, 6, last]
            remote, _ = self.prefill(p, branch)
            d.add(request(branch, remote))
        a, b = d.schedule().connector_metadata.loads
        self.assertEqual((a.num_cached_tokens, b.num_cached_tokens), (6, 4))
        self.assertEqual(a.local_block_ids[0], b.local_block_ids[0])
        self.assertEqual(a.local_block_ids[1], tail)
        self.assertNotEqual(b.local_block_ids[1], tail)
        self.assertFalse(bm.partial_block_ids)
        d.cancel_request(b.request_id)
        d.update_connector_output(ConnectorOutput(cancelled={b.remote.transfer_id},
            failures=[KVTransferFailure(a.remote.transfer_id, 'failed')]))
        self.assertFalse(bm.partial_block_ids)
        self.assertEqual(len(bm.free_block_ids), len(bm.blocks))

    def test_tail_eviction_and_parent_identity(self):
        p, d = scheduler('prefill'), scheduler('decode', blocks=4)
        tokens = list(range(5))
        self.complete_turn(p, d, tokens, [5, 6])
        other = [9, 1, 2, 3]
        self.complete_turn(p, d, other, [4])
        self.assertTrue(d.block_manager.partial_block_ids)
        # Same suffix under a different complete prefix cannot hit.
        task, _ = self.complete_turn(p, d, other + [4, 5, 6, 7], [8])
        self.assertEqual(task.num_cached_tokens, 4)
        self.assertFalse(d.block_manager.partial_block_ids)

    def test_concurrent_branches_keep_the_longest_matching_tail(self):
        p, d = scheduler('prefill'), scheduler('decode')
        tokens = list(range(5))
        first, _ = self.prefill(p, tokens)
        second, _ = self.prefill(p, tokens)
        for remote in (first, second):
            d.add(request(tokens, remote))
        a, b = d.schedule().connector_metadata.loads
        # Finish both independent copies with different generated tokens.
        for remote in (first, second):
            d.update_connector_output(ConnectorOutput(received={remote.transfer_id}))
            p.update_connector_output(ConnectorOutput(sent={remote.transfer_id}))
        d.postprocess(d.schedule(), [50, 60])
        d.postprocess(d.schedule(), [51, 61])
        for sample, branch in ((60, b), (50, a)):
            task, _ = self.complete_turn(p, d, tokens + [sample, sample + 1, 30], [31])
            self.assertEqual(task.num_cached_tokens, 6)
            self.assertEqual(task.local_block_ids[1], branch.local_block_ids[1])

    def test_history_requires_enabled_cache_and_verified_prompt(self):
        for enabled, history, legacy, hits in ((True, False, False, 4),
                                                (False, True, False, 0),
                                                (True, True, True, 0)):
            with self.subTest(enabled=enabled, history=history, legacy=legacy):
                p, d = scheduler('prefill'), scheduler('decode', enabled=enabled, history=history)
                tokens = list(range(7))
                remote, _ = self.prefill(p, tokens)
                if legacy:
                    remote = replace(remote, prompt_digest=None)
                d.add(Sequence(tokens, SamplingParams(max_tokens=3), block_size=4,
                               kv_transfer_params=remote))
                d.schedule()
                d.update_connector_output(ConnectorOutput(received={remote.transfer_id}))
                d.postprocess(d.schedule(), [7])
                d.postprocess(d.schedule(), [8])
                d.postprocess(d.schedule(), [9])
                self.assertFalse(d.block_manager.partial_block_ids)
                followup = tokens + [7, 8, 9]
                remote, _ = self.prefill(p, followup)
                d.add(request(followup, remote))
                task, = d.schedule().connector_metadata.loads
                self.assertEqual(task.num_cached_tokens, hits)

    def test_cache_hit_reservation_is_atomic_and_future_blocks_are_private(self):
        p, d = scheduler('prefill'), scheduler('decode', blocks=4)
        tokens = list(range(8))
        a, _ = self.prefill(p, tokens)
        first = request(tokens, a)
        d.add(first)
        d.schedule()
        d.update_connector_output(ConnectorOutput(received={a.transfer_id}))
        other, _ = self.prefill(p, tokens + [9] * 4)
        blocked = request(tokens + [9] * 4, other)
        d.add(blocked)
        b, _ = self.prefill(p, tokens)
        shared = request(tokens, b)
        d.add(shared)
        batch = d.schedule()
        self.assertFalse(blocked.block_table)
        self.assertEqual(batch.connector_metadata.loads[0].num_transfer_tokens, 0)
        self.assertEqual(first.block_table, shared.block_table)
        bm = d.block_manager
        self.assertEqual([bm.blocks[i].ref_count for i in first.block_table], [2, 2])
        self.assertNotEqual(bm.reserved_block_ids[first.seq_id], bm.reserved_block_ids[shared.seq_id])
        d.postprocess(batch, [7])
        d.update_connector_output(ConnectorOutput(received={b.transfer_id}))
        batch = d.schedule()
        self.assertEqual(batch.prefill_seqs, [shared])
        self.assertEqual(batch.decode_seqs, [first])
        d.postprocess(batch, [8, 9])
        self.assertEqual([bm.blocks[i].ref_count for i in shared.block_table], [1, 1])
        self.assertFalse(blocked.block_table)
        d.postprocess(d.schedule(), [10])
        self.assertEqual(d.schedule().connector_metadata.loads[0].num_cached_tokens, 8)

    def test_validate_prompt_identity_and_token_offset(self):
        tokens = list(range(5))
        remote, _ = self.prefill(scheduler('prefill'), tokens)
        with self.assertRaisesRegex(ValueError, 'prompt tokens'):
            request(tokens[::-1], remote)
        for cached in range(6):
            self.assertEqual(KVLoadTask('d', remote, (1, 2), cached).num_transfer_tokens, 5 - cached)
        for cached in (-1, 6, 1.5, True):
            with self.assertRaisesRegex(ValueError, 'integer token count'):
                KVLoadTask('d', remote, (1, 2), cached)
        d = scheduler('decode')
        legacy = replace(remote, prompt_digest=None)
        d.add(request(tokens, legacy))
        self.assertEqual(d.schedule().connector_metadata.loads[0].num_transfer_tokens, 5)
        d.update_connector_output(ConnectorOutput(received={legacy.transfer_id}))
        self.assertFalse(d.block_manager.hash_to_block_ids)
