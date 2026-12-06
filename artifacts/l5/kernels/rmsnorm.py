import torch
import triton
import triton.language as tl


def _get_autotune_configs():
    return [
        # 1D multi-row loop configs: low register pressure, weight kept in registers across rows
        triton.Config({"BLOCK_M": 1, "NUM_ITERS": 1}, num_warps=1, num_stages=1),
        triton.Config({"BLOCK_M": 1, "NUM_ITERS": 2}, num_warps=1, num_stages=2),
        triton.Config({"BLOCK_M": 1, "NUM_ITERS": 4}, num_warps=1, num_stages=2),
        triton.Config({"BLOCK_M": 1, "NUM_ITERS": 4}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_M": 1, "NUM_ITERS": 8}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_M": 1, "NUM_ITERS": 4}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 1, "NUM_ITERS": 8}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 1, "NUM_ITERS": 16}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 1, "NUM_ITERS": 8}, num_warps=8, num_stages=2),
        # 2D tiled (+ multi-row loop) configs: warp-per-row shuffle reduction & high occupancy
        triton.Config({"BLOCK_M": 2, "NUM_ITERS": 1}, num_warps=2, num_stages=1),
        triton.Config({"BLOCK_M": 2, "NUM_ITERS": 2}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_M": 2, "NUM_ITERS": 4}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 4, "NUM_ITERS": 1}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 4, "NUM_ITERS": 2}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 4, "NUM_ITERS": 2}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 8, "NUM_ITERS": 1}, num_warps=8, num_stages=1),
    ]


@triton.autotune(
    configs=_get_autotune_configs(),
    key=["M", "N"],
)
@triton.jit
def _rmsnorm_fwd_kernel(
    X,
    W,
    Y,
    M,
    N,
    stride_x,
    inv_n,
    eps,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    M_ALIGNED_64: tl.constexpr,
    LARGE_OFFSET: tl.constexpr,
    BLOCK_M: tl.constexpr,
    NUM_ITERS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64) if LARGE_OFFSET else tl.program_id(0)
    col_offs = tl.arange(0, BLOCK_N)

    if EVEN_N:
        w = tl.load(W + col_offs, eviction_policy="evict_last")
    else:
        col_mask = col_offs < N
        w = tl.load(W + col_offs, mask=col_mask, other=0.0, eviction_policy="evict_last")

    NO_ROW_MASK = M_ALIGNED_64 and ((BLOCK_M * NUM_ITERS) <= 64)

    if BLOCK_M == 1:
        row_start = pid * NUM_ITERS
        for it in tl.range(0, NUM_ITERS):
            row = row_start + it
            if NO_ROW_MASK:
                if EVEN_N:
                    row_offset = row * BLOCK_N
                    x = tl.load(X + row_offset + col_offs, eviction_policy="evict_first")
                    x_f = x.to(tl.float32)
                    mean_sq = tl.sum(x_f * x_f, axis=0) * inv_n
                    inv_rms = tl.rsqrt(mean_sq + eps)
                    y = (x_f * inv_rms).to(x.dtype) * w
                    tl.store(Y + row_offset + col_offs, y)
                else:
                    row_offset = row * stride_x
                    x = tl.load(X + row_offset + col_offs, mask=col_mask, other=0.0, eviction_policy="evict_first")
                    x_f = x.to(tl.float32)
                    mean_sq = tl.sum(x_f * x_f, axis=0) * inv_n
                    inv_rms = tl.rsqrt(mean_sq + eps)
                    y = (x_f * inv_rms).to(x.dtype) * w
                    tl.store(Y + row_offset + col_offs, y, mask=col_mask)
            else:
                if row < M:
                    if EVEN_N:
                        row_offset = row * BLOCK_N
                        x = tl.load(X + row_offset + col_offs, eviction_policy="evict_first")
                        x_f = x.to(tl.float32)
                        mean_sq = tl.sum(x_f * x_f, axis=0) * inv_n
                        inv_rms = tl.rsqrt(mean_sq + eps)
                        y = (x_f * inv_rms).to(x.dtype) * w
                        tl.store(Y + row_offset + col_offs, y)
                    else:
                        row_offset = row * stride_x
                        x = tl.load(X + row_offset + col_offs, mask=col_mask, other=0.0, eviction_policy="evict_first")
                        x_f = x.to(tl.float32)
                        mean_sq = tl.sum(x_f * x_f, axis=0) * inv_n
                        inv_rms = tl.rsqrt(mean_sq + eps)
                        y = (x_f * inv_rms).to(x.dtype) * w
                        tl.store(Y + row_offset + col_offs, y, mask=col_mask)
    else:
        row_base = pid * (BLOCK_M * NUM_ITERS)
        row_idx = tl.arange(0, BLOCK_M)
        w_2d = w[None, :]
        for it in tl.range(0, NUM_ITERS):
            rows = row_base + it * BLOCK_M + row_idx
            if EVEN_N:
                offs = rows[:, None] * BLOCK_N + col_offs[None, :]
                if NO_ROW_MASK:
                    x = tl.load(X + offs, eviction_policy="evict_first")
                    x_f = x.to(tl.float32)
                    mean_sq = tl.sum(x_f * x_f, axis=1)[:, None] * inv_n
                    inv_rms = tl.rsqrt(mean_sq + eps)
                    y = (x_f * inv_rms).to(x.dtype) * w_2d
                    tl.store(Y + offs, y)
                else:
                    r_mask = (rows < M)[:, None]
                    x = tl.load(X + offs, mask=r_mask, other=0.0, eviction_policy="evict_first")
                    x_f = x.to(tl.float32)
                    mean_sq = tl.sum(x_f * x_f, axis=1)[:, None] * inv_n
                    inv_rms = tl.rsqrt(mean_sq + eps)
                    y = (x_f * inv_rms).to(x.dtype) * w_2d
                    tl.store(Y + offs, y, mask=r_mask)
            else:
                offs = rows[:, None] * stride_x + col_offs[None, :]
                if NO_ROW_MASK:
                    mask = col_mask[None, :]
                else:
                    mask = (rows < M)[:, None] & col_mask[None, :]
                x = tl.load(X + offs, mask=mask, other=0.0, eviction_policy="evict_first")
                x_f = x.to(tl.float32)
                mean_sq = tl.sum(x_f * x_f, axis=1)[:, None] * inv_n
                inv_rms = tl.rsqrt(mean_sq + eps)
                y = (x_f * inv_rms).to(x.dtype) * w_2d
                tl.store(Y + offs, y, mask=mask)


@triton.jit
def _rmsnorm_large_n_kernel(
    X,
    W,
    Y,
    M,
    N,
    stride_x,
    inv_n,
    eps,
    LARGE_OFFSET: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) if LARGE_OFFSET else tl.program_id(0)
    row_offset = row * stride_x
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for col_start in tl.range(0, N, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X + row_offset + cols, mask=mask, other=0.0, eviction_policy="evict_first")
        x_f = x.to(tl.float32)
        acc += x_f * x_f
    mean_sq = tl.sum(acc, axis=0) * inv_n
    inv_rms = tl.rsqrt(mean_sq + eps)
    for col_start in tl.range(0, N, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X + row_offset + cols, mask=mask, other=0.0, eviction_policy="evict_first")
        w = tl.load(W + cols, mask=mask, other=0.0, eviction_policy="evict_last")
        y = (x.to(tl.float32) * inv_rms).to(x.dtype) * w
        tl.store(Y + row_offset + cols, y, mask=mask)


def run_kernel(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if not x.is_contiguous():
        x = x.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    orig_shape = x.shape
    N = orig_shape[-1]
    if x.numel() == 0:
        return torch.empty_like(x)
    M = x.numel() // N
    y = torch.empty_like(x)
    inv_n = 1.0 / N
    large_offset = (M * N) >= 2147483647

    if N <= 4096:
        BLOCK_N = triton.next_power_of_2(N)
        if BLOCK_N < 16:
            BLOCK_N = 16
        even_n = N == BLOCK_N
        m_aligned_64 = (M % 64) == 0
        grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"] * meta["NUM_ITERS"]),)
        _rmsnorm_fwd_kernel[grid](
            x,
            weight,
            y,
            M,
            N,
            N,
            inv_n,
            eps,
            BLOCK_N=BLOCK_N,
            EVEN_N=even_n,
            M_ALIGNED_64=m_aligned_64,
            LARGE_OFFSET=large_offset,
        )
    else:
        grid = (M,)
        _rmsnorm_large_n_kernel[grid](
            x,
            weight,
            y,
            M,
            N,
            N,
            inv_n,
            eps,
            LARGE_OFFSET=large_offset,
            BLOCK_N=2048,
            num_warps=8,
        )
    return y
