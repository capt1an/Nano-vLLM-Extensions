import torch
from torch import nn
import triton
import triton.language as tl

from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + idx).to(tl.int64)
    if slot == -1: return
    cols = tl.arange(0, BLOCK)
    key = tl.load(key_ptr + idx * key_stride + cols, cols < D, 0)
    value = tl.load(value_ptr + idx * value_stride + cols, cols < D, 0)
    cache_offsets = slot * D + cols
    tl.store(k_cache_ptr + cache_offsets, key, cols < D)
    tl.store(v_cache_ptr + cache_offsets, value, cols < D)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0),
                               k_cache, v_cache, slot_mapping, D, triton.next_power_of_2(D))


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        # Standalone MoE, quantization and scheduler tools do not need the
        # FlashAttention extension. Resolve it once when building attention.
        from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
        self._prefill_attention = flash_attn_varlen_func
        self._decode_attention = flash_attn_with_kvcache
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)

        split = context.split   # == num_prefill_tokens
        outputs: list[torch.Tensor] = []

        if context.has_prefill:
            q_p = q[:split]
            if context.prefill_block_tables is not None:    # prefix cache
                k_p, v_p = k_cache, v_cache
            else:
                k_p, v_p = k[:split], v[:split]
                
            o_p = self._prefill_attention(q_p, k_p, v_p,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.prefill_block_tables)
            outputs.append(o_p)

        if context.has_decode:    # decode
            q_d = q[split:]
            o_d = self._decode_attention(q_d.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.decode_block_tables, 
                                        softmax_scale=self.scale, causal=True)
            outputs.append(o_d.squeeze(1))
            
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
