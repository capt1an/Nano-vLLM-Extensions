from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus, SchedulerOutput
from nanovllm.engine.block_manager import BlockManager
from nanovllm.distributed.kv_transfer.config import PDRole
from nanovllm.distributed.kv_transfer.scheduler import PullSchedulerConnector


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.enable_continuous_batching = config.enable_continuous_batching
        self.enable_chunked_prefill = config.enable_chunked_prefill
        self.max_kv_bypasses = getattr(config, "max_kv_bypasses", 1)
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.pd_config = config.pd_config
        self.max_model_len = config.max_model_len
        self.context_capacity = min(config.max_model_len, config.num_kvcache_blocks * self.block_size)
        self.connector = PullSchedulerConnector(config.pd_config) if config.pd_config else None
        self.requests = {}
        self.remote_waiting = {}
        self.cancelled = set()
        self.handoffs = deque()
        self.failures = deque()
        self._seen_transfer_ids = set()

    def is_finished(self):
        return not (self.waiting or self.running or self.remote_waiting
                    or (self.connector and self.connector.has_pending_work()))

    def add(self, seq: Sequence):
        if self.connector:
            if seq.request_id in self.requests:
                raise ValueError("Duplicate request_id")
            if not seq.token_ids or seq.max_tokens < 1:
                raise ValueError("Nonempty prompt and positive max_tokens required")
            decode = self.pd_config.role == PDRole.DECODE
            if decode != (seq.kv_transfer_params is not None):
                raise ValueError("Only decode requests require a remote KV handoff")
            if decode and seq.kv_transfer_params.transfer_id in self._seen_transfer_ids:
                raise ValueError("Duplicate transfer attempt")
            total = seq.num_prompt_tokens + (seq.max_tokens if decode else 0)
            if total > self.max_model_len or (total + self.block_size - 1) // self.block_size > len(self.block_manager.blocks):
                raise ValueError("PD request exceeds model length or KV capacity")
            if not decode and not self.enable_chunked_prefill and seq.num_prompt_tokens > self.max_num_batched_tokens:
                raise ValueError("Prompt exceeds token budget with chunked prefill disabled")
            self.requests[seq.request_id] = seq
            if decode:
                self._seen_transfer_ids.add(seq.kv_transfer_params.transfer_id)
        elif seq.num_prompt_tokens > self.context_capacity:
            raise ValueError("Prompt exceeds model length or KV capacity")
        self.waiting.append(seq)

    # ------------------------------------------------------------------ #
    # Public dispatch                                                      #
    # ------------------------------------------------------------------ #

    def schedule(self) -> SchedulerOutput:
        if self.connector:
            return self._schedule_pd()
        if self.enable_continuous_batching:
            return self._schedule_continuous_batching()
        else:
            return self._schedule_legacy()

    def _reuse_pd_prefix(self, seq: Sequence) -> bool:
        # An old handoff only describes lengths. Never mix its KV with a
        # token-keyed prefix or publish the imported blocks under that key.
        remote = seq.kv_transfer_params
        return self.pd_config.enable_prefix_caching and (remote is None or remote.prompt_digest is not None)

    def _cache_computed_blocks(self, seq: Sequence) -> bool:
        if not self.connector:
            return True
        if self.pd_config.role == PDRole.DECODE:
            # The received prompt was indexed on transfer completion. Its
            # one-token replay for logits must not republish a shared block.
            if seq.is_prefill or not self.pd_config.enable_decode_history_caching:
                return False
        return self._reuse_pd_prefix(seq)

    def _reuse_decode_tail(self, seq: Sequence) -> bool:
        return (self.pd_config.role == PDRole.DECODE
                and self.pd_config.enable_decode_history_caching
                and self.pd_config.enable_partial_block_reuse
                and self._reuse_pd_prefix(seq))

    def _finish_pd_prefill(self, seq: Sequence):
        seq.status = SequenceStatus.FINISHED
        _, handoff = self.connector.request_finished(seq, tuple(seq.block_table))
        self.handoffs.append((seq.request_id, handoff))

    def _schedule_pd(self):
        # Reserve full footprints at admission: PD never preempts into a local
        # prompt recomputation. Scan waiting requests so one large request does
        # not block smaller requests that fit while transfers are in flight.
        for _ in range(len(self.waiting)):
            seq = self.waiting.popleft()
            if len(self.running) + len(self.remote_waiting) >= self.max_num_seqs:
                self.waiting.append(seq)
                continue
            is_decode = self.pd_config.role == PDRole.DECODE
            total = seq.num_prompt_tokens + (seq.max_tokens if is_decode else 0)
            count = (total + self.block_size - 1) // self.block_size
            if not self.block_manager.allocate_pd(seq, count, reuse_prefix=self._reuse_pd_prefix(seq),
                                                  reuse_partial=self._reuse_decode_tail(seq)):
                self.waiting.append(seq)
                continue
            if is_decode:
                tokens, _ = self.connector.get_num_new_matched_tokens(seq, seq.num_cached_tokens)
                seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
                self.remote_waiting[seq.request_id] = seq
                self.connector.update_state_after_alloc(seq, tuple(seq.block_table), tokens)
            elif not seq.is_prefill:
                # Full aligned hit. Publish another lease without a forward pass.
                self._finish_pd_prefill(seq)
            else:
                seq.status = SequenceStatus.RUNNING
                self.running.append(seq)

        prefill, decode = [], []
        budget = self.max_num_batched_tokens
        # Round-robin within each phase; ready decode requests get first choice.
        candidates = sorted(self.running, key=lambda seq: seq.is_prefill)
        for seq in candidates:
            if not budget:
                break
            if not self.enable_continuous_batching and (prefill or decode):
                if seq.is_prefill != bool(prefill):
                    continue
            needed = seq.num_prefill_tokens_remaining if seq.is_prefill else 1
            if seq.is_prefill and not self.enable_chunked_prefill and needed > budget:
                continue
            seq.num_scheduled_tokens = min(needed, budget)
            if seq.is_prefill:
                prefill.append(seq)
            else:
                self.block_manager.may_append(seq)
                decode.append(seq)
            budget -= seq.num_scheduled_tokens
            self.running.remove(seq)
            self.running.append(seq)
        output = SchedulerOutput(prefill + decode, len(prefill),
                                 sum(seq.num_scheduled_tokens for seq in prefill))
        output.connector_metadata = self.connector.build_connector_meta(output)
        return output

    def update_connector_output(self, output):
        if not self.connector:
            return
        failures = {event.transfer_id: event.message for event in output.failures}
        terminal = output.received | output.sent | output.cancelled | failures.keys()
        for transfer_id in terminal:
            request_id = self.connector.pending.get(transfer_id)
            seq = self.requests.get(request_id)
            if seq is None:  # Late/duplicate event from an old attempt.
                continue
            if transfer_id in output.received and request_id not in self.cancelled:
                self.remote_waiting.pop(request_id, None)
                if self._reuse_pd_prefix(seq):
                    self.block_manager.hash_blocks(seq, end_token=seq.num_prompt_tokens)
                # Full prompt KV has no logits. Recompute its last token on D.
                seq.num_cached_tokens = seq.num_prompt_tokens - 1
                seq.status = SequenceStatus.RUNNING
                self.running.append(seq)
            else:
                if transfer_id in failures:
                    self.failures.append((request_id, failures[transfer_id]))
                self._release_pd(seq)
        self.connector.update_connector_output(output)

    def _release_pd(self, seq, *, cache_decode_tail=False):
        self.remote_waiting.pop(seq.request_id, None)
        self.requests.pop(seq.request_id, None)
        self.cancelled.discard(seq.request_id)
        seq.status = SequenceStatus.FINISHED
        self.block_manager.deallocate(seq, cache_decode_tail=cache_decode_tail)

    def cancel_request(self, request_id):
        if not self.connector:
            raise ValueError("Cancellation interface currently requires PD")
        seq = self.requests.get(request_id)
        if seq is None:
            return
        for queue in (self.waiting, self.running):
            if seq in queue:
                queue.remove(seq)
        if request_id in self.connector.pending.values():
            self.cancelled.add(request_id)
            self.connector.cancel_request(seq)
        else:
            self._release_pd(seq)

    def shutdown(self):
        """Reclaim scheduler ownership only AFTER worker transport shutdown."""
        if self.connector:
            self.waiting.clear()
            self.running.clear()
            for seq in list(self.requests.values()):
                self._release_pd(seq)
            self.connector.pending.clear()
            self.connector.shutdown()

    # ------------------------------------------------------------------ #
    # Continuous batching (new)                                            #
    # ------------------------------------------------------------------ #

    def _schedule_continuous_batching(self) -> SchedulerOutput:
        prefill_seqs: list[Sequence] = []
        decode_seqs: list[Sequence] = []
        budget = self.max_num_batched_tokens
        scheduled = []

        # Running decodes precede the single partial prefill: a partial chunk
        # consumes the remaining token budget, so it is always admitted last.
        # Preempt only unscheduled requests; their KV may fund the current step.
        while self.running and budget and len(scheduled) < self.max_num_seqs:
            seq = self.running.popleft()
            if seq.is_prefill:
                seq.num_scheduled_tokens = min(seq.num_prefill_tokens_remaining, budget)
                prefill_seqs.append(seq)
            else:
                while not self.block_manager.can_append(seq) and self.running:
                    self.preempt(self.running.pop())
                if not self.block_manager.can_append(seq):
                    self.preempt(seq)
                    break
                self.block_manager.may_append(seq)
                seq.num_scheduled_tokens = 1
                decode_seqs.append(seq)
            budget -= seq.num_scheduled_tokens
            scheduled.append(seq)
        self.running.extendleft(reversed(scheduled))

        while self.waiting and budget and len(self.running) < self.max_num_seqs:
            head = self.waiting[0]
            seq = head
            hits = self.block_manager.can_allocate(head)
            if hits < 0:
                if head.num_kv_bypasses >= self.max_kv_bypasses or len(self.waiting) < 2:
                    break
                seq = self.waiting[1]
                hits = self.block_manager.can_allocate(seq)
                if hits < 0:
                    break

            needed = seq.prefill_end - hits * self.block_size
            if not self._prefill_fits(seq, needed, budget):
                break

            self.block_manager.allocate(seq, hits)
            if seq is head:
                self.waiting.popleft()
            else:
                del self.waiting[1]
                head.num_kv_bypasses += 1
            seq.num_scheduled_tokens = min(needed, budget)
            budget -= seq.num_scheduled_tokens
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)
            prefill_seqs.append(seq)

        if not prefill_seqs and not decode_seqs:
            raise RuntimeError(
                "Continuous batching scheduler: nothing scheduled. "
                "This usually means the KV cache is exhausted or "
                "enable_chunked_prefill=False and no sequence fits in max_num_batched_tokens."
            )

        all_seqs = prefill_seqs + decode_seqs
        return SchedulerOutput(
            seqs=all_seqs,
            num_prefill_seqs=len(prefill_seqs),
            num_prefill_tokens=sum(s.num_scheduled_tokens for s in prefill_seqs),
        )

    def _prefill_fits(self, seq, needed, budget):
        if needed <= budget or self.enable_chunked_prefill:
            return True
        if needed > self.max_num_batched_tokens:
            # Generated history can outgrow a full batch and still needs replay.
            if seq.num_completion_tokens:
                return True
            if not self.running:
                # All earlier work has drained, so no new cache hit can make
                # this prompt runnable. Leave subsequent requests serviceable.
                self.waiting.remove(seq)
                seq.status = SequenceStatus.FINISHED
                raise ValueError(f"Request {seq.request_id} needs {needed} uncached prompt tokens "
                                 f"with chunking disabled and budget {self.max_num_batched_tokens}")
        return False

    # ------------------------------------------------------------------ #
    # Legacy scheduling (original nano-vllm behaviour)                     #
    # ------------------------------------------------------------------ #

    def _schedule_legacy(self) -> SchedulerOutput:
        """Replicate the original nano-vllm scheduler.

        Key differences from ``_schedule_continuous_batching``:

        * A single step is **either** pure prefill **or** pure decode — never a
          mix of both.
        * Prefill is attempted first; decode only runs when no prefill is
          possible.
        * Chunked prefill is governed by ``enable_chunked_prefill``:

          - ``True``  (default): the **first** sequence in the prefill batch
            may be partially scheduled (chunked).  All subsequent sequences
            must fit entirely in the remaining token budget.  This matches the
            original nano-vllm behaviour prior to continuous batching.
          - ``False``: **every** prefill sequence must fit entirely — if the
            next sequence does not fit, the prefill phase ends immediately.
        """
        scheduled_seqs: list[Sequence] = []
        num_batched_tokens = 0

        # ── prefill ──────────────────────────────────────────────────────
        while self.waiting and len(self.running) < self.max_num_seqs and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break

            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens_needed = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens_needed = seq.num_tokens - seq.num_cached_tokens

            # Chunked-prefill policy for legacy mode
            if remaining < num_tokens_needed and scheduled_seqs:
                break
            if not self._prefill_fits(seq, num_tokens_needed, remaining):
                break

            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)

            seq.num_scheduled_tokens = min(num_tokens_needed, remaining)
            num_batched_tokens += seq.num_scheduled_tokens

            # Original logic: only move to running when prefill is complete
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            # All prefill — even if the first seq was only partially filled,
            # it's still a "prefill batch" (the model uses flash_attn_varlen_func).
            return SchedulerOutput(
                seqs=scheduled_seqs,
                num_prefill_seqs=len(scheduled_seqs),
                num_prefill_tokens=sum(s.num_scheduled_tokens for s in scheduled_seqs),
            )

        # ── decode ───────────────────────────────────────────────────────
        while self.running and len(scheduled_seqs) < min(self.max_num_seqs, self.max_num_batched_tokens):
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)

        if not scheduled_seqs:
            raise RuntimeError(
                "Legacy scheduler: nothing scheduled in decode phase. "
                "This usually means the KV cache is exhausted or all prompts "
                "are longer than max_num_batched_tokens with chunked prefill disabled."
            )
        self.running.extendleft(reversed(scheduled_seqs))
        return SchedulerOutput(
            seqs=scheduled_seqs,
            num_prefill_seqs=0,
            num_prefill_tokens=0,
        )

    # ------------------------------------------------------------------ #
    # Bookkeeping                                                          #
    # ------------------------------------------------------------------ #

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.prefill_end = len(seq)
        seq.num_kv_bypasses = 0
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, output: SchedulerOutput, token_ids: list[int]):
        """Update sequence state after the model has run.

        Parameters
        ----------
        output:
            The :class:`SchedulerOutput` that was used to build this step's
            batch.  We need it to know which seqs are prefill vs decode and
            how many tokens each was scheduled for.
        token_ids:
            One sampled token per sequence in ``output.seqs``.  For prefill
            seqs that have not finished their prompt yet (partial chunk), the
            token is meaningless and will be discarded – only the KV cache
            accounting matters.
        """
        pd_prefill = self.connector and self.pd_config.role == PDRole.PREFILL
        for seq, token_id in zip(output.seqs, token_ids):
            # Publish the inputs of the completed forward, before appending
            # the sampled token (which has no KV yet).
            if self._cache_computed_blocks(seq):
                self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0

            # Prefill seq that still has un-prefilled tokens: skip token emit.
            if seq.is_prefill:
                continue

            if pd_prefill:
                self.running.remove(seq)
                self._finish_pd_prefill(seq)
                continue

            seq.append_token(token_id)
            if (
                (not seq.ignore_eos and token_id == self.eos)
                or seq.num_completion_tokens == seq.max_tokens
                or seq.num_cached_tokens == self.context_capacity
            ):
                seq.status = SequenceStatus.FINISHED
                if self.connector:
                    self._release_pd(seq, cache_decode_tail=self._reuse_decode_tail(seq))
                else:
                    self.block_manager.deallocate(seq)
                # running.remove is O(n) but the list is short in practice.
                if seq in self.running:
                    self.running.remove(seq)
