from collections import OrderedDict

import numpy as np
import xxhash

from nanovllm.engine.sequence import Sequence


class EvictableBlockQueue:
    """An O(1) queue for every block whose reference count is zero.

    Cached blocks and blocks without reusable contents intentionally share the
    same queue. Cached blocks are kept in LRU order at the back; uncached
    blocks are returned to the front so they can be reused without evicting a
    useful prefix.
    """

    def __init__(self, block_ids):
        self._block_ids = OrderedDict.fromkeys(block_ids)

    def __len__(self):
        return len(self._block_ids)

    def __iter__(self):
        return iter(self._block_ids)

    def popleft(self) -> int:
        if not self._block_ids:
            raise RuntimeError("No evictable KV cache block is available")
        block_id, _ = self._block_ids.popitem(last=False)
        return block_id

    def append(self, block_id: int):
        assert block_id not in self._block_ids
        self._block_ids[block_id] = None

    def appendleft(self, block_id: int):
        self.append(block_id)
        self._block_ids.move_to_end(block_id, last=False)

    def remove(self, block_id: int):
        del self._block_ids[block_id]

    def __contains__(self, block_id: int):
        return block_id in self._block_ids


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []
        self.partial_key: tuple[int, int] | None = None

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        # Duplicate physical blocks can contain the same prefix when requests
        # are computed together, so one hash may map to multiple block IDs.
        self.hash_to_block_ids: dict[int, set[int]] = {}
        # Idle decode tails, bucketed by preceding block hash and first token.
        self.partial_block_ids: dict[tuple[int, int], set[int]] = {}
        self.free_block_ids = EvictableBlockQueue(range(num_blocks))
        self.reserved_block_ids: dict[int, list[int]] = {}

    def allocate_pd(self, seq: Sequence, total_blocks: int, *, reuse_prefix: bool,
                    reuse_partial: bool = False) -> bool:
        """Pin local hits and reserve the rest of the PD footprint.

        Future decode blocks are held separately so block_table only describes
        the current sequence. Admission either reserves everything or changes nothing.
        """
        if seq.block_table or seq.seq_id in self.reserved_block_ids:
            raise ValueError("Sequence already has KV blocks")
        if total_blocks < seq.num_blocks:
            raise ValueError("Reservation cannot be shorter than the prompt")
        # P does not need logits and D replays the last prompt token
        # read-only. Even an aligned final block can be shared.
        hits = self._cached_prefix(seq, seq.num_prompt_tokens // self.block_size) if reuse_prefix else []
        # A partial hit always occupies one idle block, just like a miss.
        if not self._fits(total_blocks, hits):
            return False
        self._allocate_prompt(seq, hits, reuse_partial=reuse_prefix and reuse_partial)
        self.reserved_block_ids[seq.seq_id] = [
            self._allocate_block() for _ in range(total_blocks - seq.num_blocks)
        ]
        return True

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _cache_block(self, block: Block):
        self.hash_to_block_ids.setdefault(block.hash, set()).add(block.block_id)

    def _uncache_block(self, block: Block):
        if block.partial_key is not None:
            ids = self.partial_block_ids[block.partial_key]
            ids.remove(block.block_id)
            if not ids:
                del self.partial_block_ids[block.partial_key]
            block.partial_key = None
            block.token_ids = []
        if block.hash == -1:
            return
        block_ids = self.hash_to_block_ids.get(block.hash)
        if block_ids is not None:
            block_ids.discard(block.block_id)
            if not block_ids:
                del self.hash_to_block_ids[block.hash]
        block.hash = -1
        block.token_ids = []

    def _find_cached_block(self, block_hash: int, token_ids: list[int]):
        idle_match = None
        for block_id in self.hash_to_block_ids.get(block_hash, ()):
            block = self.blocks[block_id]
            if block.token_ids == token_ids:
                # Sharing an already used block consumes no evictable block,
                # so prefer it when duplicate physical copies exist.
                if block.ref_count > 0:
                    return block
                idle_match = block
        return idle_match

    def _cache_decode_tail(self, seq: Sequence):
        # The final sampled token is in token_ids but has no KV yet.
        end = seq.num_cached_tokens
        index, valid = divmod(end, self.block_size)
        if not valid:
            return
        block = self.blocks[seq.block_table[index]]
        assert block.ref_count == 1 and block.hash == -1 and block.partial_key is None
        parent = self.blocks[seq.block_table[index - 1]].hash if index else -1
        block.token_ids = seq.token_ids[index * self.block_size:end]
        block.partial_key = (parent, block.token_ids[0])
        self.partial_block_ids.setdefault(block.partial_key, set()).add(block.block_id)

    def _find_decode_tail(self, seq: Sequence, hits: list[Block]) -> tuple[Block | None, int]:
        start = len(hits) * self.block_size
        if start == seq.num_prompt_tokens:
            return None, 0
        key = (hits[-1].hash if hits else -1, seq.token_ids[start])
        limit = min(self.block_size - 1, seq.num_prompt_tokens - start)
        best, matched = None, 0
        for block_id in self.partial_block_ids.get(key, ()):
            block = self.blocks[block_id]
            assert block.ref_count == 0
            count = min(limit, len(block.token_ids))
            if count <= matched:
                continue
            for i in range(1, count):
                if block.token_ids[i] != seq.token_ids[start + i]:
                    count = i
                    break
            if count > matched:
                best, matched = block, count
                if matched == limit:
                    break
        return best, matched

    def _allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        self._uncache_block(block)
        block.reset()
        return block_id

    def _touch_block(self, block: Block):
        if block.ref_count == 0:
            self.free_block_ids.remove(block.block_id)
        block.ref_count += 1

    def _cached_prefix(self, seq: Sequence, limit: int) -> list[Block]:
        h = -1
        hits = []
        for i in range(limit):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block = self._find_cached_block(h, token_ids)
            if block is None:
                break
            hits.append(block)
        return hits

    def _fits(self, total_blocks: int, hits: list[Block]) -> bool:
        # A cached block with ref_count == 0 is still in the free queue. It
        # must be reserved by this request and cannot also fund a new block.
        return total_blocks - sum(block.ref_count > 0 for block in hits) <= len(self.free_block_ids)

    def can_allocate(self, seq: Sequence) -> int:
        hits = self._cached_prefix(seq, seq.num_blocks - 1)
        return len(hits) if self._fits(seq.num_blocks, hits) else -1

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        hits = self._cached_prefix(seq, num_cached_blocks)
        assert len(hits) == num_cached_blocks
        self._allocate_prompt(seq, hits)

    def _allocate_prompt(self, seq: Sequence, hits: list[Block], *, reuse_partial: bool = False):
        assert not seq.block_table
        for block in hits:
            self._touch_block(block)
            seq.block_table.append(block.block_id)
        seq.num_cached_tokens = len(hits) * self.block_size
        if reuse_partial:
            tail, count = self._find_decode_tail(seq, hits)
            if tail is not None:
                # Take exclusive ownership before any allocation or suffix
                # write. Concurrent branches can only share the full blocks.
                self._touch_block(tail)
                self._uncache_block(tail)
                seq.block_table.append(tail.block_id)
                seq.num_cached_tokens += count
        for _ in range(len(seq.block_table), seq.num_blocks):
            seq.block_table.append(self._allocate_block())

    def deallocate(self, seq: Sequence, *, cache_decode_tail: bool = False):
        if cache_decode_tail:
            self._cache_decode_tail(seq)
        # Releasing in reverse order makes request-specific suffix blocks
        # eviction candidates before the more reusable prefix blocks.
        blocks = seq.block_table + self.reserved_block_ids.pop(seq.seq_id, [])
        for block_id in reversed(blocks):
            block = self.blocks[block_id]
            assert block.ref_count > 0
            block.ref_count -= 1
            if block.ref_count == 0:
                if block.hash == -1 and block.partial_key is None:
                    self.free_block_ids.appendleft(block_id)
                else:
                    self.free_block_ids.append(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        return (len(seq.block_table) >= seq.num_blocks
                or bool(self.reserved_block_ids.get(seq.seq_id))
                or bool(len(self.free_block_ids)))

    def may_append(self, seq: Sequence):
        if len(seq.block_table) < seq.num_blocks:
            reserved = self.reserved_block_ids.get(seq.seq_id)
            seq.block_table.append(reserved.pop() if reserved else self._allocate_block())

    def hash_blocks(self, seq: Sequence, *, end_token: int | None = None):
        """Publish only newly completed blocks after compute or a successful READ."""
        if end_token is None:
            end_token = seq.num_cached_tokens + seq.num_scheduled_tokens
        start = seq.num_cached_tokens // self.block_size
        end = end_token // self.block_size
        if start == end:
            return
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self._cache_block(block)

    def print_status(self):
        print("=" * 80)
        print("Block Manager Status")
        print(f"Total blocks: {len(self.blocks)}")
        print(f"Used blocks: {sum(block.ref_count > 0 for block in self.blocks)}")
        print(f"Evictable blocks: {len(self.free_block_ids)}")
        print(f"Cached blocks: {sum(block.hash != -1 or block.partial_key is not None for block in self.blocks)}")
        print("-" * 80)
        print("Eviction order (first to last):")
        print(list(self.free_block_ids))
        print("-" * 80)
        print("Block details:")
        for block in self.blocks:
            if block.ref_count > 0:
                state = "USED"
            elif block.hash != -1 or block.partial_key is not None:
                state = "CACHED"
            else:
                state = "FREE"
            print(
                f"Block {block.block_id:4d} | "
                f"{state:6s} | "
                f"ref={block.ref_count} | "
                f"hash={block.hash} | "
                f"tokens={block.token_ids[:8]}"
                f"{'...' if len(block.token_ids) > 8 else ''}"
            )
        print("-" * 80)
        print("hash_to_block_ids:")
        for h, block_ids in self.hash_to_block_ids.items():
            print(f"{h} -> blocks {sorted(block_ids)}")
        print("=" * 80)
