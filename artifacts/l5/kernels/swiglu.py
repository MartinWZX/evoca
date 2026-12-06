import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 512, "BLOCKS_PER_CTA": 1}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE": 1024, "BLOCKS_PER_CTA": 1}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE": 1024, "BLOCKS_PER_CTA": 2}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_SIZE": 1024, "BLOCKS_PER_CTA": 4}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_SIZE": 2048, "BLOCKS_PER_CTA": 1}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE": 2048, "BLOCKS_PER_CTA": 2}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE": 2048, "BLOCKS_PER_CTA": 4}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE": 4096, "BLOCKS_PER_CTA": 1}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE": 4096, "BLOCKS_PER_CTA": 2}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE": 4096, "BLOCKS_PER_CTA": 4}, num_warps=16, num_stages=3),
    ],
    key=["n_elements"],
)
@triton.jit
def _swiglu_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    BLOCKS_PER_CTA: tl.constexpr,
    HAS_TAIL: tl.constexpr,
):
    pid = tl.program_id(0)
    base_offs = tl.arange(0, BLOCK_SIZE)

    if BLOCKS_PER_CTA == 1:
        offs = tl.max_contiguous(tl.multiple_of(pid * BLOCK_SIZE + base_offs, BLOCK_SIZE), BLOCK_SIZE)
        if HAS_TAIL:
            mask = offs < n_elements
            g_raw = tl.load(gate_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first")
            u_raw = tl.load(up_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first")
        else:
            g_raw = tl.load(gate_ptr + offs, eviction_policy="evict_first")
            u_raw = tl.load(up_ptr + offs, eviction_policy="evict_first")

        g = g_raw.to(tl.float32)
        u = u_raw.to(tl.float32)
        out = tl.fdiv(g, 1.0 + tl.exp2(g * (-1.4426950408889634))) * u
        out = out.to(g_raw.dtype)

        if HAS_TAIL:
            tl.store(out_ptr + offs, out, mask=mask)
        else:
            tl.store(out_ptr + offs, out)
    else:
        num_progs = tl.num_programs(0)
        for i in range(BLOCKS_PER_CTA):
            block_idx = pid + i * num_progs
            offs = tl.max_contiguous(tl.multiple_of(block_idx * BLOCK_SIZE + base_offs, BLOCK_SIZE), BLOCK_SIZE)
            if HAS_TAIL:
                mask = offs < n_elements
                g_raw = tl.load(gate_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first")
                u_raw = tl.load(up_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first")
            else:
                g_raw = tl.load(gate_ptr + offs, eviction_policy="evict_first")
                u_raw = tl.load(up_ptr + offs, eviction_policy="evict_first")

            g = g_raw.to(tl.float32)
            u = u_raw.to(tl.float32)
            out = tl.fdiv(g, 1.0 + tl.exp2(g * (-1.4426950408889634))) * u
            out = out.to(g_raw.dtype)

            if HAS_TAIL:
                tl.store(out_ptr + offs, out, mask=mask)
            else:
                tl.store(out_ptr + offs, out)


def run_kernel(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if not gate.is_contiguous():
        gate = gate.contiguous()
    if not up.is_contiguous():
        up = up.contiguous()

    out = torch.empty_like(gate)
    n_elements = gate.numel()
    if n_elements == 0:
        return out

    # Max tile per CTA is 4096 * 4 = 16384; all powers-of-2 shapes >= 16384 take the zero-mask fast path
    has_tail = (n_elements & 16383) != 0
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"] * meta["BLOCKS_PER_CTA"]),)
    _swiglu_kernel[grid](
        gate,
        up,
        out,
        n_elements,
        HAS_TAIL=has_tail,
    )
    return out
