from copy import copy
from dataclasses import dataclass, field
from enum import Enum, auto
from itertools import count
from uuid import uuid4

from nanovllm.sampling_params import SamplingParams
from nanovllm.distributed.kv_transfer.metadata import ConnectorMetadata, KVTransferParams, prompt_digest


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()
    WAITING_FOR_REMOTE_KVS = auto()


@dataclass
class SchedulerOutput:
    """Describes the composition of one scheduled step.

    Replaces the old ``(seqs, is_prefill: bool)`` tuple.  A step may now
    contain *both* prefill tokens and decode tokens (mixed batch), so a
    single boolean is no longer sufficient.

    Attributes
    ----------
    seqs:
        All sequences participating in this step, prefill sequences first,
        decode sequences after.  The ordering matches the token layout that
        ``prepare_inputs`` will build.
    num_prefill_seqs:
        Number of leading entries in ``seqs`` that are still in the prefill
        phase.  ``seqs[num_prefill_seqs:]`` are all decode sequences.
    num_prefill_tokens:
        Total token count contributed by the prefill sequences in this step
        (sum of ``seq.num_scheduled_tokens`` for prefill seqs).  This is the
        split point that the attention kernel and ``run_model`` use to decide
        whether CUDA graphs can be used.
    """
    seqs: list["Sequence"]
    num_prefill_seqs: int
    num_prefill_tokens: int
    connector_metadata: ConnectorMetadata | None = None

    # ------------------------------------------------------------------ #
    # Convenience helpers                                                  #
    # ------------------------------------------------------------------ #

    @property
    def prefill_seqs(self) -> list["Sequence"]:
        return self.seqs[:self.num_prefill_seqs]

    @property
    def decode_seqs(self) -> list["Sequence"]:
        return self.seqs[self.num_prefill_seqs:]

    @property
    def has_prefill(self) -> bool:
        return self.num_prefill_tokens > 0
    
    @property
    def has_decode(self) -> bool:
        return len(self.seqs) - self.num_prefill_seqs > 0

    @property
    def is_pure_decode(self) -> bool:
        return self.num_prefill_tokens == 0

    def __len__(self) -> int:
        return len(self.seqs)


class Sequence:
    block_size = 256
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params=SamplingParams(), *,
                 request_id: str | None = None,
                 kv_transfer_params: KVTransferParams | None = None,
                 block_size: int | None = None):
        if not token_ids:
            raise ValueError("A nonempty prompt is required")
        self.block_size = type(self).block_size if block_size is None else block_size
        if request_id is not None and not request_id.strip():
            raise ValueError("request_id must be nonempty")
        if kv_transfer_params is not None:
            if kv_transfer_params.num_tokens != len(token_ids):
                raise ValueError("PD handoff must cover the full prompt")
            if kv_transfer_params.block_size != self.block_size:
                raise ValueError("PD handoff block_size must match the local block_size")
            digest = kv_transfer_params.prompt_digest
            if digest is not None and digest != prompt_digest(token_ids):
                raise ValueError("PD handoff does not match the prompt tokens")
        self.seq_id = next(Sequence.counter)
        # seq_id retains local output ordering; request_id identifies this request
        # across control messages. Transfer attempts have their own transfer_id.
        self.request_id = request_id if request_id is not None else uuid4().hex
        self.kv_transfer_params = kv_transfer_params
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.prefill_end = len(token_ids)
        self.num_kv_bypasses = 0
        self.num_cached_tokens = 0
        self.num_scheduled_tokens = 0
        self.block_table = []
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    # ------------------------------------------------------------------ #
    # Prefill-phase helpers                                                #
    # ------------------------------------------------------------------ #

    @property
    def is_prefill(self) -> bool:
        """A preempted sequence must also rebuild KV for its generated history."""
        return self.num_cached_tokens < self.prefill_end

    @property
    def num_computed_tokens(self) -> int:
        """Alias for ``num_cached_tokens``, emphasising the prefill viewpoint.

        ``num_cached_tokens`` tracks how many tokens (prompt + previously
        generated) have their KV cache written.  During chunked prefill this
        equals the number of prompt tokens processed so far, which is exactly
        what the scheduler needs to know to compute the next chunk's slice.
        """
        return self.num_cached_tokens

    @property
    def num_prefill_tokens_remaining(self) -> int:
        """Input tokens still to compute in the current (re)prefill."""
        return max(0, self.prefill_end - self.num_cached_tokens)

    # ------------------------------------------------------------------ #
    # Existing interface (unchanged)                                       #
    # ------------------------------------------------------------------ #

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i * self.block_size: (i + 1) * self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def __getstate__(self):
        # Compact TP execution snapshot, NOT a full scheduler checkpoint or
        # P-to-D request handoff. Decode workers only need the last token.
        last_state = self.last_token if not self.is_prefill else self.token_ids
        return (
            self.num_tokens,
            self.num_prompt_tokens,
            self.num_cached_tokens,
            self.num_scheduled_tokens,
            self.block_table,
            last_state,
            self.seq_id,
            self.request_id,
            self.status,
            self.kv_transfer_params,
            self.temperature,
            self.max_tokens,
            self.ignore_eos,
            self.prefill_end,
            self.block_size,
        )

    def __setstate__(self, state):
        (
            self.num_tokens,
            self.num_prompt_tokens,
            self.num_cached_tokens,
            self.num_scheduled_tokens,
            self.block_table,
            last_state,
            self.seq_id,
            self.request_id,
            self.status,
            self.kv_transfer_params,
            self.temperature,
            self.max_tokens,
            self.ignore_eos,
            *layout,
        ) = state
        self.prefill_end, self.block_size = layout or (self.num_prompt_tokens, type(self).block_size)
        self.num_kv_bypasses = 0
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state

    def __repr__(self):
        return (
            f"Sequence("
            f"seq_id={self.seq_id}, "
            f"status={self.status.name}, "
            f"tokens={self.num_tokens}, "
            f"prompt={self.num_prompt_tokens}, "
            f"cached={self.num_cached_tokens}, "
            f"scheduled={self.num_scheduled_tokens}, "
            f"prefill={self.is_prefill}"
            f")"
        )
