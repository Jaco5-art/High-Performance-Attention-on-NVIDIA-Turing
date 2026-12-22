import torch


def _heads(q, k, v):
    """BSHD -> BHSD; expand KV heads for the mathematical reference only."""
    if q.ndim != 4 or k.shape != v.shape or q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1]:
        raise ValueError('Expected equal-length BSHD self-attention tensors')
    if q.shape[2] % k.shape[2]:
        raise ValueError('Query heads must be divisible by KV heads')
    g = q.shape[2] // k.shape[2]
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    return q, k.repeat_interleave(g, dim=1) if g > 1 else k, v.repeat_interleave(g, dim=1) if g > 1 else v


def reference(q, k, v, causal=False):
    q, k, v = _heads(q, k, v)
    s = (q @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5
    if causal:
        mask = torch.ones(s.shape[-2:], device=s.device, dtype=torch.bool).triu(1)
        s = s.masked_fill(mask, -torch.inf)
    return (s.softmax(dim=-1) @ v).transpose(1, 2).contiguous()


def tiled_attention(q, k, v, causal=False, block_m=128, block_n=128):
    """Exact attention recurrence; FP32 (or FP64) reference, not a fused GPU kernel."""
    if block_m < 1 or block_n < 1:
        raise ValueError('Tile sizes must be positive')
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q, k, v = _heads(*(x.to(dtype) for x in (q, k, v)))
    n, d = q.shape[-2:]
    chunks = []
    for i in range(0, n, block_m):
        qi = q[..., i:i + block_m, :]
        m = torch.full_like(qi[..., :1], -torch.inf)
        l = torch.zeros_like(m)
        u = torch.zeros_like(qi)
        for j in range(0, n, block_n):
            if causal and j >= i + qi.shape[-2]:
                break
            kj, vj = k[..., j:j + block_n, :], v[..., j:j + block_n, :]
            s = (qi @ kj.transpose(-2, -1)) * d ** -0.5
            if causal:
                rows = torch.arange(i, i + qi.shape[-2], device=q.device)
                cols = torch.arange(j, j + kj.shape[-2], device=q.device)
                s = s.masked_fill(cols[None, :] > rows[:, None], -torch.inf)
            new_m = torch.maximum(m, s.amax(dim=-1, keepdim=True))
            # Each query has at least one valid key in the first tile.
            alpha = torch.exp(m - new_m)
            p = torch.exp(s - new_m)
            l = alpha * l + p.sum(dim=-1, keepdim=True)
            u = alpha * u + p @ vj
            m = new_m
        chunks.append(u / l)
    return torch.cat(chunks, dim=-2).transpose(1, 2).contiguous()


def flash(q, k, v, causal=False):
    from flash_attention_interface import flash_attn_func
    return flash_attn_func(q, k, v, softmax_scale=q.shape[-1] ** -0.5, causal=causal)


def sdpa(q, k, v, causal=False):
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from torch.nn.functional import scaled_dot_product_attention
    q, k, v = _heads(q, k, v)
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        result = scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)
    return result.transpose(1, 2).contiguous()


def inputs(b, n, h, d, kv_heads=None, seed=42, device='cuda', dtype=torch.float16):
    g = torch.Generator(device=device).manual_seed(seed)
    hk = h if kv_heads is None else kv_heads
    return tuple(torch.randn(shape, generator=g, device=device, dtype=dtype) for shape in [(b,n,h,d),(b,n,hk,d),(b,n,hk,d)])
