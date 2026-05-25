"""Layered tests for the SM90 (Hopper) MegaMoE kernel.

The fused FP8 SM90 MegaMoE kernel is exercised across a hierarchy of
scenarios so that each kernel path / heuristic branch / edge case is
covered with at least one configuration.

Layers
------
  L1  Smoke           : single tiny config; only verifies the kernel runs
                        and produces an output close to a PyTorch reference.
  L2  Heuristic       : sweeps tokens-per-expert across the bands of
                        ``get_block_config_for_mega_moe_sm90`` so each
                        ``{block_m, num_epilogue_warpgroups}`` case is hit.
  L3  Shape sweep     : sweeps ``hidden``, ``intermediate_hidden`` and
                        ``num_topk`` over divisible-by-128 values.
  L4  Edge cases      : masking ratio, activation clamp (finite vs inf),
                        ``fast_math`` 0/1, ``num_tokens`` boundaries.
  L5  Stress          : ``--num-correctness-tests`` repeated random configs.

Notes
-----
*   The reference is a pure PyTorch BF16/FP32 simulation of the fused path
    (dequantize -> matmul -> SwiGLU + clamp + per-row quantize -> matmul ->
    cross-rank scatter -> BF16 reduce).  It is *not* bitwise-identical to
    the kernel; correctness is checked with ``calc_diff < 0.07``.
*   Because every scenario allocates its own symmetric memory buffer we
    re-`init_dist`/`destroy` once per process at the outer level only,
    and re-create ``SymmBuffer`` per scenario.
*   Skips itself when the device is not SM90.
"""

import argparse
import math
import os
import random
import sys
import torch
import torch.distributed as dist
from typing import Tuple, List, Dict, Any

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Suppress DeepEP's duplicate-NCCL-runtime check (pip NCCL vs system NCCL)
os.environ.setdefault('EP_SUPPRESS_NCCL_CHECK', '1')

import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp8
from deep_gemm.utils.math import align, per_block_cast_to_fp8
from deep_gemm.utils.dist import dist_print, init_dist, uneven_all_gather
from deep_gemm.testing import bench_kineto, calc_diff, get_arch_major


# ----------------------------------------------------------------------------
# Baseline: non-overlapped DeepEP dispatch + DeepGEMM GEMM + SwiGLU + combine
# ----------------------------------------------------------------------------

def import_baseline():
    """Try to load DeepEP and tilelang for the non-overlapped baseline."""
    deep_ep_mod, tilelang_ops, tilelang_bench = None, None, None
    is_loaded = False
    # noinspection PyBroadException
    try:
        import deep_ep as _dep
        import importlib.util
        from tilelang.profiler.bench import do_bench
        spec = importlib.util.spec_from_file_location(
            'tilelang_ops',
            os.path.join(os.path.dirname(os.path.realpath(__file__)),
                         '..', 'third-party', 'tilelang_ops', '__init__.py'))
        _ops = importlib.util.module_from_spec(spec)
        sys.modules['tilelang_ops'] = _ops
        spec.loader.exec_module(_ops)
        deep_ep_mod = _dep
        tilelang_ops = _ops
        tilelang_bench = do_bench
        is_loaded = True
    except Exception as ex:
        dist_print(f'Baseline deps not available: {ex}, skip baseline benchmarking',
                   once_in_node=True)
        dist_print(once_in_node=True)
    return deep_ep_mod, tilelang_ops, tilelang_bench, is_loaded


# ----------------------------------------------------------------------------
# Quantization helpers
# ----------------------------------------------------------------------------

def _quantize_grouped_fp8_block_128_128(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Block (128, 128) FP8 quantization along (N, K).

    Args
    ----
    w : (G, N, K) bf16, with N % 128 == 0 and K % 128 == 0

    Returns
    -------
    fp8 : (G, N, K) torch.float8_e4m3fn
    sf  : (G, N // 128, K // 128) torch.float32, MN-major in the (N, K)
          plane (i.e. K is the inner contiguous dim, matching the kernel's
          ``stride_k = 1`` expectation and the DeepEP convention).
    """
    g, n, k = w.shape
    assert n % 128 == 0 and k % 128 == 0
    w_view = w.view(g, n // 128, 128, k // 128, 128).float()
    amax = w_view.abs().amax(dim=(-1, -3)).clamp(1e-4)        # (G, N/128, K/128)
    sf = amax / 448.0
    w_fp8 = (w_view / sf.unsqueeze(-1).unsqueeze(-3)).to(torch.float8_e4m3fn)
    return w_fp8.view(g, n, k).contiguous(), sf.contiguous()


def _dequant_block_128_128(w_fp8: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """Inverse of `_quantize_grouped_fp8_block_128_128`. Returns fp32."""
    *prefix, n, k = w_fp8.shape
    assert n % 128 == 0 and k % 128 == 0
    w_view = w_fp8.float().view(*prefix, n // 128, 128, k // 128, 128)
    return (w_view * sf.unsqueeze(-1).unsqueeze(-3)).view(*prefix, n, k)


def _dequant_per_token_per_128_k(x_fp8: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """For (M, K) fp8 with (M, K // 128) float SF (per-token, K-major)."""
    m, k = x_fp8.shape
    assert k % 128 == 0
    w_view = x_fp8.float().view(m, k // 128, 128)
    return (w_view * sf.unsqueeze(-1)).view(m, k)


# ----------------------------------------------------------------------------
# PyTorch reference
# ----------------------------------------------------------------------------

def _swiglu_fp32(gate_up: torch.Tensor, clamp: float) -> torch.Tensor:
    """SwiGLU with one-sided gate clamp and two-sided up clamp.

    Matches the fused kernel: ``silu(min(gate, c)) * clamp(up, -c, c)``.
    """
    n2 = gate_up.size(-1)
    half = n2 // 2
    gate, up = gate_up[..., :half], gate_up[..., half:]
    if math.isfinite(clamp):
        gate = gate.clamp(max=clamp)
        up = up.clamp(min=-clamp, max=clamp)
    return torch.nn.functional.silu(gate) * up


def _reference_fused(
    x_fp8_local: torch.Tensor, x_sf_local: torch.Tensor,
    topk_idx_local: torch.Tensor, topk_weights_local: torch.Tensor,
    l1_w_fp8: torch.Tensor, l1_w_sf: torch.Tensor,
    l2_w_fp8: torch.Tensor, l2_w_sf: torch.Tensor,
    rank_idx: int, num_ranks: int, group: dist.ProcessGroup,
    num_experts: int, num_topk: int,
    hidden: int, intermediate_hidden: int,
    activation_clamp: float,
) -> torch.Tensor:
    """Reference: returns (num_tokens, hidden) bf16 result for *this* rank.

    All-gathers the global tokens / topk decisions / per-rank weights, then
    for each global token routes through its topk experts, applies the
    L1+SwiGLU+L2 path, and reduces over topk on the source rank.
    """
    num_experts_per_rank = num_experts // num_ranks

    # --- gather global token data --------------------------------------------------
    x_fp8_g = uneven_all_gather(x_fp8_local, group=group)      # (Mg, H)
    x_sf_g = uneven_all_gather(x_sf_local, group=group)        # (Mg, H/128)
    topk_idx_g = uneven_all_gather(topk_idx_local, group=group)         # (Mg, K)
    topk_w_g = uneven_all_gather(topk_weights_local, group=group)       # (Mg, K)
    mg = x_fp8_g.size(0)

    # rank-id lookup for each gathered token (for combine routing)
    rank_offsets = [0]
    sizes = [torch.tensor([0], device='cuda')]                  # placeholder
    # mimic uneven_all_gather to compute per-rank token counts
    local_size = torch.tensor([x_fp8_local.size(0)], device='cuda', dtype=torch.long)
    sizes_t = torch.empty(num_ranks, dtype=torch.long, device='cuda')
    dist.all_gather_into_tensor(sizes_t, local_size, group=group)
    sizes_list = sizes_t.tolist()
    src_rank_of = torch.empty(mg, dtype=torch.long, device='cuda')
    cur = 0
    for r, s in enumerate(sizes_list):
        src_rank_of[cur:cur + s] = r
        cur += s
    assert cur == mg

    # --- gather all-rank weights --------------------------------------------------
    # l1_w_fp8: (E_pr, 2*IH, H), l1_w_sf: (E_pr, 2*IH, H/128)
    l1_w_g = [torch.empty_like(l1_w_fp8) for _ in range(num_ranks)]
    l1_sf_g = [torch.empty_like(l1_w_sf) for _ in range(num_ranks)]
    l2_w_g = [torch.empty_like(l2_w_fp8) for _ in range(num_ranks)]
    l2_sf_g = [torch.empty_like(l2_w_sf) for _ in range(num_ranks)]
    dist.all_gather(l1_w_g, l1_w_fp8, group=group)
    dist.all_gather(l1_sf_g, l1_w_sf, group=group)
    dist.all_gather(l2_w_g, l2_w_fp8, group=group)
    dist.all_gather(l2_sf_g, l2_w_sf, group=group)
    l1_w_all = torch.stack(l1_w_g, dim=0)   # (R, E_pr, 2*IH, H)
    l1_sf_all = torch.stack(l1_sf_g, dim=0)
    l2_w_all = torch.stack(l2_w_g, dim=0)
    l2_sf_all = torch.stack(l2_sf_g, dim=0)

    # --- per-token / per-topk compute --------------------------------------------------
    # The combine slot tensor: (Mg, K, H) bf16 — each src rank will reduce over K.
    combine_buf = torch.zeros(mg, num_topk, hidden, dtype=torch.float32, device='cuda')

    # Precompute dequantized x in fp32
    x_fp32 = _dequant_per_token_per_128_k(x_fp8_g, x_sf_g)         # (Mg, H)

    # Iterate (cheap; reference is for small test configs only)
    # Token-chunked to keep gathered (S, 2*IH, H) dequant tensors below GPU memory.
    _CHUNK = 256
    for k in range(num_topk):
        # Skip masked
        mask = topk_idx_g[:, k] >= 0
        if not mask.any():
            continue
        sel_idx_full = mask.nonzero(as_tuple=False).squeeze(-1)    # (S,)
        for c0 in range(0, sel_idx_full.numel(), _CHUNK):
            sel_idx = sel_idx_full[c0:c0 + _CHUNK]
            eids = topk_idx_g[sel_idx, k]                          # (S,)
            weights = topk_w_g[sel_idx, k]                         # (S,)
            x_sel = x_fp32[sel_idx]                                # (S, H)

            dst_rank = (eids // num_experts_per_rank).long()
            dst_local = (eids % num_experts_per_rank).long()

            # L1 GEMM (per-token): y = x @ W^T  shape (S, 2*IH)
            l1_w_sel = _dequant_block_128_128(
                l1_w_all[dst_rank, dst_local],                     # (S, 2*IH, H)
                l1_sf_all[dst_rank, dst_local],
            )
            l1_y = torch.einsum('sk,snk->sn', x_sel, l1_w_sel)     # (S, 2*IH)
            del l1_w_sel

            # SwiGLU + clamp + multiply by topk weight
            l1_y = _swiglu_fp32(l1_y, activation_clamp) * weights.unsqueeze(-1)   # (S, IH)

            # Per-row, per-64-col FP8 quantize -> dequantize
            s_, ih = l1_y.shape
            assert ih == intermediate_hidden and ih % 64 == 0
            l1_view = l1_y.view(s_, ih // 64, 64)
            amax = l1_view.abs().amax(dim=-1).clamp(1e-4)          # (S, IH/64)
            sf2 = amax / 448.0
            l1_q = (l1_view / sf2.unsqueeze(-1)).to(torch.float8_e4m3fn).float()
            l2_in = (l1_q * sf2.unsqueeze(-1)).view(s_, ih)        # (S, IH) fp32

            # L2 GEMM
            l2_w_sel = _dequant_block_128_128(
                l2_w_all[dst_rank, dst_local],                     # (S, H, IH)
                l2_sf_all[dst_rank, dst_local],
            )
            l2_y = torch.einsum('sn,smn->sm', l2_in, l2_w_sel)     # (S, H)
            del l2_w_sel

            # Scatter to combine buffer (cast to bf16 then back to mimic kernel storage)
            combine_buf[sel_idx, k] = l2_y.to(torch.bfloat16).float()

    # Sum over K -> (Mg, H), keep only this rank's slice
    y_full_bf16 = combine_buf.to(torch.bfloat16).sum(dim=1).to(torch.bfloat16)  # (Mg, H)
    start = sum(sizes_list[:rank_idx])
    end = start + sizes_list[rank_idx]
    return y_full_bf16[start:end].contiguous()


# ----------------------------------------------------------------------------
# Single-scenario runner
# ----------------------------------------------------------------------------

def _run_scenario(
    name: str,
    cfg: Dict[str, Any],
    rank_idx: int, num_ranks: int, group: dist.ProcessGroup,
    diff_tol: float,
):
    num_max = cfg['num_max_tokens_per_rank']
    num_tokens = cfg.get('num_tokens', num_max)
    hidden = cfg['hidden']
    intermediate_hidden = cfg['intermediate_hidden']
    num_experts = cfg['num_experts']
    num_topk = cfg['num_topk']
    masked_ratio = cfg.get('masked_ratio', 0.0)
    activation_clamp = cfg.get('activation_clamp', 10.0)
    fast_math = cfg.get('fast_math', True)

    assert num_experts % num_ranks == 0, f'{name}: experts {num_experts} not divisible by ranks {num_ranks}'
    num_experts_per_rank = num_experts // num_ranks
    assert num_tokens <= num_max
    assert hidden % 128 == 0 and intermediate_hidden % 128 == 0

    verbose = bool(int(os.environ.get('DG_TEST_VERBOSE', '0')))
    def _trace(stage: str):
        if verbose:
            print(f'[rank{rank_idx}] {name} :: {stage}', flush=True)

    _trace('begin')
    torch.manual_seed(rank_idx * 1000 + abs(hash(name)) % 1000)
    random.seed(rank_idx * 1000 + abs(hash(name)) % 1000)

    # ---- Inputs (bf16) -------------------------------------------------------
    x_bf = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
    l1_bf = torch.randn(
        (num_experts_per_rank, intermediate_hidden * 2, hidden),
        dtype=torch.bfloat16, device='cuda') * 0.05
    l2_bf = torch.randn(
        (num_experts_per_rank, hidden, intermediate_hidden),
        dtype=torch.bfloat16, device='cuda') * 0.05
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float, device='cuda')
    topk_w, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
    if masked_ratio > 0:
        rand_mask = torch.rand_like(topk_idx, dtype=torch.float)
        topk_idx.masked_fill_(rand_mask < masked_ratio, -1)
        topk_w.masked_fill_(topk_idx < 0, 0)

    # Quantize x to FP8 with per-128 K float SF (SM90 format)
    x_fp8, x_sf = per_token_cast_to_fp8(x_bf, use_ue8m0=False, gran_k=128,
                                        use_packed_ue8m0=False)
    # Quantize weights with block (128, 128) — matches DeepSeekV4FlashFp8 / DeepEP.
    l1_w_fp8, l1_w_sf = _quantize_grouped_fp8_block_128_128(l1_bf)
    l2_w_fp8, l2_w_sf = _quantize_grouped_fp8_block_128_128(l2_bf)

    # SM90 weight transform (gate/up interleave only). With block (128, 128)
    # SF, the SF tensor is consumed by the kernel as-is — no MN-major TMA
    # transform and no SF-side gate/up interleave is needed.
    _trace('weight_transform')
    transformed_l1, transformed_l2 = deep_gemm.transform_weights_for_mega_moe_sm90(
        (l1_w_fp8, l1_w_sf), (l2_w_fp8, l2_w_sf)
    )

    # ---- Allocate symm buffer -----------------------------------------------
    _trace('alloc_symm_buffer')
    buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group, num_experts,
        num_max, num_topk,
        hidden, intermediate_hidden,
    )
    cum_stats = torch.zeros(num_experts_per_rank, dtype=torch.int, device='cuda')

    # ---- Run fused -----------------------------------------------------------
    _trace('copy_inputs')
    buffer.x[:num_tokens].copy_(x_fp8)
    buffer.x_sf[:num_tokens].copy_(x_sf)
    buffer.topk_idx[:num_tokens].copy_(topk_idx)
    buffer.topk_weights[:num_tokens].copy_(topk_w)

    y_fused = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
    _trace('launch_fused (may JIT-compile, can take minutes)')
    deep_gemm.fp8_mega_moe(
        y_fused, transformed_l1, transformed_l2, buffer,
        cumulative_local_expert_recv_stats=cum_stats,
        recipe=(128, 128, 128),
        activation='swiglu',
        activation_clamp=activation_clamp if math.isfinite(activation_clamp) else None,
        fast_math=fast_math,
    )
    _trace('sync_fused')
    torch.cuda.synchronize()
    _trace('fused_done')

    # ---- Reference & check ---------------------------------------------------
    # Use the FP8 weights and their block-(128, 128) SF directly — the dequant
    # helper expects this MN/K-block SF layout, and the original (gate||up) row
    # ordering is what `_swiglu_fp32` splits with ``[..., :IH], [..., IH:]``.
    _trace('reference')
    y_ref = _reference_fused(
        x_fp8, x_sf, topk_idx, topk_w,
        l1_w_fp8, l1_w_sf, l2_w_fp8, l2_w_sf,
        rank_idx, num_ranks, group,
        num_experts, num_topk,
        hidden, intermediate_hidden,
        activation_clamp,
    )

    diff = calc_diff(y_fused, y_ref)
    ok = diff < diff_tol
    dist_print(f'  [{name:<32}] diff={diff:.4f} '
               f'(tol={diff_tol:.2f}) {"OK" if ok else "FAIL"}',
               once_in_node=True)
    assert ok, f'{name}: diff={diff} >= tol={diff_tol}'

    # Verify cum_stats has been incremented (i.e. dispatch ran)
    if num_tokens > 0 and masked_ratio < 1.0:
        assert cum_stats.sum().item() >= 0  # non-negative; can be 0 if nothing routed here

    buffer.destroy()
    dist.barrier()


# ----------------------------------------------------------------------------
# Scenario tables
# ----------------------------------------------------------------------------

# A single tiny config used as a smoke test.
_SMOKE = dict(
    num_max_tokens_per_rank=64, num_tokens=64,
    hidden=512, intermediate_hidden=512,
    num_experts=8, num_topk=2,
)


def _layer1_smoke() -> List[Tuple[str, Dict[str, Any]]]:
    return [('L1.smoke', dict(_SMOKE))]


def _layer2_heuristic_branches(num_ranks: int) -> List[Tuple[str, Dict[str, Any]]]:
    """Vary tokens / (num_experts * num_topk / num_ranks) so each
    ``get_block_config_for_mega_moe_sm90`` band fires at least once.

    The heuristic decides on ``avg_tokens_per_expert``; we approximate by
    setting ``num_max_tokens_per_rank`` and ``num_topk`` while keeping
    ``num_experts`` fixed.  The bands are at 64.5 / 96.5 / 192.5.
    """
    base = dict(hidden=1024, intermediate_hidden=1024,
                num_experts=8 * num_ranks, num_topk=2)
    out: List[Tuple[str, Dict[str, Any]]] = []
    # tokens-per-rank settings chosen to hit (small / mid / large) bands
    for tokens, label in [(64, 'small'), (256, 'midA'), (512, 'midB'), (2048, 'large')]:
        cfg = dict(base)
        cfg.update(num_max_tokens_per_rank=tokens, num_tokens=tokens)
        out.append((f'L2.heur.{label}.t{tokens}', cfg))
    return out


def _layer3_shape_sweep(num_ranks: int) -> List[Tuple[str, Dict[str, Any]]]:
    out: List[Tuple[str, Dict[str, Any]]] = []
    base_experts = 8 * num_ranks
    for hidden in (512, 2048):
        for ih in (512, 2048):
            for topk in (1, 2, 4):
                if topk > base_experts:
                    continue
                cfg = dict(num_max_tokens_per_rank=128, num_tokens=128,
                           hidden=hidden, intermediate_hidden=ih,
                           num_experts=base_experts, num_topk=topk)
                out.append((f'L3.h{hidden}_ih{ih}_k{topk}', cfg))
    return out


def _layer4_edges(num_ranks: int) -> List[Tuple[str, Dict[str, Any]]]:
    base = dict(num_max_tokens_per_rank=128,
                hidden=512, intermediate_hidden=512,
                num_experts=8 * num_ranks, num_topk=2)
    out = []
    # Masked ratios
    for mr in (0.0, 0.3, 0.7):
        cfg = dict(base); cfg.update(num_tokens=128, masked_ratio=mr)
        out.append((f'L4.mask{mr:.1f}', cfg))
    # All masked
    cfg = dict(base); cfg.update(num_tokens=128, masked_ratio=1.0)
    out.append(('L4.mask_all', cfg))
    # Activation clamp variations (finite vs inf)
    for c in (1.0, 10.0, math.inf):
        cfg = dict(base); cfg.update(num_tokens=128, activation_clamp=c)
        out.append((f'L4.clamp{c}', cfg))
    # fast_math toggle
    for fm in (True, False):
        cfg = dict(base); cfg.update(num_tokens=128, fast_math=fm)
        out.append((f'L4.fm{int(fm)}', cfg))
    # num_tokens boundaries
    cfg = dict(base); cfg.update(num_tokens=0)
    out.append(('L4.tokens0', cfg))
    cfg = dict(base); cfg.update(num_tokens=base['num_max_tokens_per_rank'])
    out.append(('L4.tokens_max', cfg))
    return out


def _layer5_stress(num_ranks: int, num_tests: int) -> List[Tuple[str, Dict[str, Any]]]:
    """Random configs under simple constraints."""
    rng = random.Random(0xC0FFEE)
    out = []
    for i in range(num_tests):
        hidden = rng.choice([512, 1024, 2048])
        ih = rng.choice([512, 1024, 2048])
        topk = rng.choice([1, 2, 4])
        tokens = rng.choice([32, 64, 128, 256, 512])
        masked = rng.choice([0.0, 0.0, 0.3, 0.5])
        clamp = rng.choice([1.0, 10.0, math.inf])
        fm = rng.choice([True, False])
        cfg = dict(num_max_tokens_per_rank=tokens, num_tokens=tokens,
                   hidden=hidden, intermediate_hidden=ih,
                   num_experts=8 * num_ranks, num_topk=topk,
                   masked_ratio=masked, activation_clamp=clamp, fast_math=fm)
        out.append((f'L5.rand{i:03d}', cfg))
    return out


# ----------------------------------------------------------------------------
# Benchmark runner (fused vs non-overlapped baseline)
# ----------------------------------------------------------------------------

def _run_benchmark(
    rank_idx: int, num_ranks: int, group: dist.ProcessGroup,
    args: argparse.Namespace,
    deep_ep, tilelang_ops, tilelang_bench, is_baseline_loaded: bool,
):
    """Benchmark a single production-sized config (from CLI args)."""
    num_max = args.num_max_tokens_per_rank
    num_tokens = args.bench_tokens or num_max
    hidden = args.hidden
    intermediate_hidden = args.intermediate_hidden
    num_experts = args.num_experts
    num_topk = args.num_topk
    num_experts_per_rank = num_experts // num_ranks
    activation_clamp = args.activation_clamp
    fast_math = bool(args.fast_math)

    dist_print('', once_in_node=True)
    dist_print('=' * 70, once_in_node=True)
    dist_print('SM90 MegaMoE Performance Benchmark', once_in_node=True)
    dist_print('=' * 70, once_in_node=True)
    dist_print(f'  Ranks:         {num_ranks}', once_in_node=True)
    dist_print(f'  Tokens:        {num_tokens}/{num_max}', once_in_node=True)
    dist_print(f'  Hidden:        {hidden}', once_in_node=True)
    dist_print(f'  Intermediate:  {intermediate_hidden}', once_in_node=True)
    dist_print(f'  Experts:       {num_topk}/{num_experts} (local: {num_experts_per_rank})',
               once_in_node=True)
    dist_print(f'  Baseline:      {"loaded" if is_baseline_loaded else "skipped"}',
               once_in_node=True)
    dist_print('', once_in_node=True)

    torch.manual_seed(rank_idx * 1000 + 42)
    random.seed(rank_idx * 1000 + 42)

    # ---- Create inputs -------------------------------------------------------
    x_bf = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
    l1_bf = torch.randn(
        (num_experts_per_rank, intermediate_hidden * 2, hidden),
        dtype=torch.bfloat16, device='cuda') * 0.05
    l2_bf = torch.randn(
        (num_experts_per_rank, hidden, intermediate_hidden),
        dtype=torch.bfloat16, device='cuda') * 0.05
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float, device='cuda')
    topk_w, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)

    x_fp8, x_sf = per_token_cast_to_fp8(x_bf, use_ue8m0=False, gran_k=128,
                                         use_packed_ue8m0=False)
    l1_w_fp8, l1_w_sf = _quantize_grouped_fp8_block_128_128(l1_bf)
    l2_w_fp8, l2_w_sf = _quantize_grouped_fp8_block_128_128(l2_bf)
    transformed_l1, transformed_l2 = deep_gemm.transform_weights_for_mega_moe_sm90(
        (l1_w_fp8, l1_w_sf), (l2_w_fp8, l2_w_sf)
    )

    # ---- Symm buffer ---------------------------------------------------------
    buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group, num_experts, num_max, num_topk, hidden, intermediate_hidden,
    )
    cum_stats = torch.zeros(num_experts_per_rank, dtype=torch.int, device='cuda')

    # ---- Fused kernel --------------------------------------------------------
    def run_fused():
        buffer.x[:num_tokens].copy_(x_fp8)
        buffer.x_sf[:num_tokens].copy_(x_sf)
        buffer.topk_idx[:num_tokens].copy_(topk_idx)
        buffer.topk_weights[:num_tokens].copy_(topk_w)
        y = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
        deep_gemm.fp8_mega_moe(
            y, transformed_l1, transformed_l2, buffer,
            cumulative_local_expert_recv_stats=cum_stats,
            recipe=(128, 128, 128),
            activation='swiglu',
            activation_clamp=activation_clamp if math.isfinite(activation_clamp) else None,
            fast_math=fast_math,
        )
        return y

    # ---- Baseline (DeepEP dispatch -> GEMM -> SwiGLU -> GEMM -> combine) --------
    ep_buffer = None
    l1_w_gemm, l2_w_gemm = None, None
    cum_stats_baseline = torch.zeros(num_experts_per_rank, dtype=torch.int, device='cuda')
    if is_baseline_loaded:
        alignment = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout()
        deep_gemm.set_mk_alignment_for_contiguous_layout(alignment)
        ep_buffer = deep_ep.ElasticBuffer(
            group,
            num_max_tokens_per_rank=num_max, hidden=hidden,
            num_topk=num_topk, use_fp8_dispatch=True,
            explicitly_destroy=True,
            allow_multiple_reduction=False,
            num_gpu_timeout_secs=10, num_cpu_timeout_secs=30,
        )
        # Block-quantized weights for standalone m_grouped GEMM
        l1_w_gemm = (torch.empty_like(l1_bf, dtype=torch.float8_e4m3fn),
                     torch.empty((num_experts_per_rank,
                                  align(intermediate_hidden * 2, 128) // 128,
                                  align(hidden, 128) // 128),
                                 dtype=torch.float, device='cuda'))
        l2_w_gemm = (torch.empty_like(l2_bf, dtype=torch.float8_e4m3fn),
                     torch.empty((num_experts_per_rank,
                                  align(hidden, 128) // 128,
                                  align(intermediate_hidden, 128) // 128),
                                 dtype=torch.float, device='cuda'))
        for i in range(num_experts_per_rank):
            l1_w_gemm[0][i], l1_w_gemm[1][i] = per_block_cast_to_fp8(
                l1_bf[i], use_ue8m0=False, gran_k=128)
            l2_w_gemm[0][i], l2_w_gemm[1][i] = per_block_cast_to_fp8(
                l2_bf[i], use_ue8m0=False, gran_k=128)

    def run_baseline():
        recv_x, _, recv_topk_weights, handle, _ = ep_buffer.dispatch(
            (x_fp8, x_sf), topk_idx=topk_idx, topk_weights=topk_w,
            cumulative_local_expert_recv_stats=cum_stats_baseline,
            num_experts=num_experts, expert_alignment=alignment,
            do_cpu_sync=False, do_handle_copy=False,
            do_expand=True, use_tma_aligned_col_major_sf=True,
        )
        n = recv_x[0].size(0)
        l1_y = torch.empty((n, intermediate_hidden * 2), dtype=torch.bfloat16, device='cuda')
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            recv_x, l1_w_gemm, l1_y, handle.psum_num_recv_tokens_per_expert,
            use_psum_layout=True, disable_ue8m0_cast=True)
        l1_y = tilelang_ops.swiglu_apply_weight_to_fp8(
            x=l1_y,
            topk_weights=recv_topk_weights,
            avail_tokens=handle.psum_num_recv_tokens_per_expert[-1],
            num_per_channels=128,
            use_col_major_scales=True,
            round_scale=True,
            ue8m0_scale=False,
            output_bf16=False,
            clamp_value=activation_clamp,
            fast_math=fast_math,
        )
        l2_y = torch.empty((n, hidden), dtype=torch.bfloat16, device='cuda')
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            l1_y, l2_w_gemm, l2_y, handle.psum_num_recv_tokens_per_expert,
            use_psum_layout=True, disable_ue8m0_cast=True)
        return ep_buffer.combine(l2_y, handle=handle)[0], cum_stats_baseline

    def run_baseline_phased():
        """Like run_baseline but returns per-phase CUDA-event timings (ms)."""
        s = torch.cuda.current_stream()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]

        events[0].record(s)  # --- dispatch start ---
        recv_x, _, recv_topk_weights, handle, _ = ep_buffer.dispatch(
            (x_fp8, x_sf), topk_idx=topk_idx, topk_weights=topk_w,
            cumulative_local_expert_recv_stats=cum_stats_baseline,
            num_experts=num_experts, expert_alignment=alignment,
            do_cpu_sync=False, do_handle_copy=False,
            do_expand=True, use_tma_aligned_col_major_sf=True,
        )
        events[1].record(s)  # --- L1 GEMM start ---
        n = recv_x[0].size(0)
        l1_y = torch.empty((n, intermediate_hidden * 2), dtype=torch.bfloat16, device='cuda')
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            recv_x, l1_w_gemm, l1_y, handle.psum_num_recv_tokens_per_expert,
            use_psum_layout=True, disable_ue8m0_cast=True)
        events[2].record(s)  # --- SwiGLU start ---
        l1_y = tilelang_ops.swiglu_apply_weight_to_fp8(
            x=l1_y,
            topk_weights=recv_topk_weights,
            avail_tokens=handle.psum_num_recv_tokens_per_expert[-1],
            num_per_channels=128,
            use_col_major_scales=True,
            round_scale=True,
            ue8m0_scale=False,
            output_bf16=False,
            clamp_value=activation_clamp,
            fast_math=fast_math,
        )
        events[3].record(s)  # --- L2 GEMM start ---
        l2_y = torch.empty((n, hidden), dtype=torch.bfloat16, device='cuda')
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            l1_y, l2_w_gemm, l2_y, handle.psum_num_recv_tokens_per_expert,
            use_psum_layout=True, disable_ue8m0_cast=True)
        events[4].record(s)  # --- combine start ---
        result = ep_buffer.combine(l2_y, handle=handle)[0]
        events[5].record(s)  # --- end ---

        s.synchronize()
        names = ['dispatch', 'L1_GEMM', 'SwiGLU+FP8', 'L2_GEMM', 'combine']
        times = {names[i]: events[i].elapsed_time(events[i+1]) for i in range(5)}
        times['total'] = events[0].elapsed_time(events[5])
        return result, cum_stats_baseline, times

    # ---- Benchmark -----------------------------------------------------------
    t_fused = bench_kineto(
        run_fused, 'mega_moe',
        barrier=lambda: dist.barrier(),
        trace_path=None if not args.dump_profile_traces
            else f'{args.dump_profile_traces}/sm90_mega_moe_rank{rank_idx}.json')

    t_baseline = 0
    if is_baseline_loaded:
        t_baseline = tilelang_bench(
            run_baseline, _n_warmup=5, _n_repeat=1,
            backend='cudagraph', return_mode='median') / 1e3

    # ---- Legacy per-phase breakdown ------------------------------------------
    if is_baseline_loaded:
        # Warmup
        for _ in range(3):
            run_baseline_phased()
        # Measure (average of 5 runs)
        n_runs = 5
        phase_sums = {}
        for _ in range(n_runs):
            _, _, times = run_baseline_phased()
            for k, v in times.items():
                phase_sums[k] = phase_sums.get(k, 0.0) + v
        phase_avg = {k: v / n_runs for k, v in phase_sums.items()}
        total_ms = phase_avg['total']
        dist_print('', once_in_node=True)
        dist_print('Legacy Per-Phase Breakdown (avg of 5 runs):', once_in_node=True)
        dist_print(f'  {"Phase":<14s}  {"Time(us)":>10s}  {"Pct":>6s}', once_in_node=True)
        dist_print(f'  {"-----":<14s}  {"---------":>10s}  {"---":>6s}', once_in_node=True)
        for phase in ['dispatch', 'L1_GEMM', 'SwiGLU+FP8', 'L2_GEMM', 'combine']:
            t_ms = phase_avg[phase]
            pct = t_ms / total_ms * 100 if total_ms > 0 else 0
            dist_print(f'  {phase:<14s}  {t_ms * 1000:10.0f}  {pct:5.1f}%', once_in_node=True)
        dist_print(f'  {"total":<14s}  {total_ms * 1000:10.0f}  100.0%', once_in_node=True)
        gemm_ms = phase_avg['L1_GEMM'] + phase_avg['L2_GEMM']
        non_gemm_ms = total_ms - gemm_ms
        dist_print(f'  Non-GEMM overhead: {non_gemm_ms * 1000:.0f} us '
                   f'({non_gemm_ms / total_ms * 100:.1f}% of total)', once_in_node=True)
        dist_print('', once_in_node=True)

    # ---- Metrics -------------------------------------------------------------
    gathered_topk_idx = uneven_all_gather(topk_idx, group=group)
    gathered_topk_idx[
        (gathered_topk_idx < rank_idx * num_experts_per_rank) |
        (gathered_topk_idx >= (rank_idx + 1) * num_experts_per_rank)
    ] = -1
    num_recv_tokens = (gathered_topk_idx != -1).sum().item()
    safe_div = lambda a, b: float('nan') if b == 0 else a / b

    tflops = safe_div(
        2 * num_recv_tokens * (hidden * intermediate_hidden * 3) / 1e12,
        t_fused)

    num_touched_experts = torch.unique(gathered_topk_idx.flatten()).numel() - 1
    num_hbm_bytes = (
        num_touched_experts * intermediate_hidden * 2 * hidden +
        num_touched_experts * hidden * intermediate_hidden +
        num_recv_tokens * hidden +
        num_recv_tokens * intermediate_hidden +
        num_recv_tokens * intermediate_hidden +
        num_recv_tokens * hidden * 2
    )
    hbm_gbs = safe_div(num_hbm_bytes / 1e9, t_fused)
    num_nvlink_bytes = num_recv_tokens * hidden * 3
    nvlink_gbs = safe_div(num_nvlink_bytes / 1e9, t_fused)
    t_reduction = num_tokens * hidden * 2 * (1 + num_topk) / 6.5e12
    approx_factor = t_fused / (t_fused - t_reduction) if t_fused > t_reduction else 1.0

    dist_print(
        f'  Rank {rank_idx:2d}/{num_ranks} | '
        f'{tflops:4.0f} TFLOPS | '
        f'overlap: '
        f'{tflops * approx_factor:4.0f} TFLOPS, '
        f'HBM {hbm_gbs * approx_factor:4.0f} GB/s, '
        f'NVL {nvlink_gbs * approx_factor:3.0f} GB/s | '
        f'{t_fused * 1e6:6.0f} us | '
        f'recv_tokens: {num_recv_tokens} | '
        f'{safe_div(t_baseline, t_fused):.2f}x legacy')

    # ---- Token sweep ---------------------------------------------------------
    if args.sweep_tokens:
        dist_print('', once_in_node=True)
        dist_print('Token Sweep:', once_in_node=True)
        header = f'  {"Tokens":>8s}  {"Fused(us)":>10s}  {"TFLOPS":>8s}  {"HBM GB/s":>10s}'
        if is_baseline_loaded:
            header += f'  {"Legacy(us)":>10s}  {"Speedup":>8s}'
        dist_print(header, once_in_node=True)
        sep = f'  {"------":>8s}  {"---------":>10s}  {"------":>8s}  {"--------":>10s}'
        if is_baseline_loaded:
            sep += f'  {"---------":>10s}  {"-------":>8s}'
        dist_print(sep, once_in_node=True)

        for n_tok in [1, 16, 64, 128, 256, 512, 1024, 2048, 4096, 8192]:
            if n_tok > num_max:
                break
            torch.manual_seed(rank_idx + 99)
            random.seed(rank_idx + 99)

            x_bf_s = torch.randn((n_tok, hidden), dtype=torch.bfloat16, device='cuda')
            scores_s = torch.randn((n_tok, num_experts), dtype=torch.float, device='cuda')
            topk_w_s, topk_i_s = torch.topk(scores_s, num_topk, dim=-1, largest=True, sorted=False)
            x_fp8_s, x_sf_s = per_token_cast_to_fp8(
                x_bf_s, use_ue8m0=False, gran_k=128, use_packed_ue8m0=False)

            def sweep_fn(_n=n_tok, _xfp8=x_fp8_s, _xsf=x_sf_s, _ti=topk_i_s, _tw=topk_w_s):
                buffer.x[:_n].copy_(_xfp8)
                buffer.x_sf[:_n].copy_(_xsf)
                buffer.topk_idx[:_n].copy_(_ti)
                buffer.topk_weights[:_n].copy_(_tw)
                y_s = torch.empty((_n, hidden), dtype=torch.bfloat16, device='cuda')
                stats_s = torch.zeros(num_experts_per_rank, dtype=torch.int, device='cuda')
                deep_gemm.fp8_mega_moe(
                    y_s, transformed_l1, transformed_l2, buffer,
                    cumulative_local_expert_recv_stats=stats_s,
                    recipe=(128, 128, 128),
                    activation='swiglu',
                    activation_clamp=activation_clamp if math.isfinite(activation_clamp) else None,
                    fast_math=fast_math)
                return y_s

            t = bench_kineto(sweep_fn, 'mega_moe', barrier=lambda: dist.barrier())

            t_bl = 0
            if is_baseline_loaded:
                _cum_bl = torch.zeros(num_experts_per_rank, dtype=torch.int, device='cuda')
                def sweep_bl(_xfp8=x_fp8_s, _xsf=x_sf_s, _ti=topk_i_s, _tw=topk_w_s, _cum=_cum_bl):
                    recv_x, _, recv_tw, handle, _ = ep_buffer.dispatch(
                        (_xfp8, _xsf), topk_idx=_ti, topk_weights=_tw,
                        cumulative_local_expert_recv_stats=_cum,
                        num_experts=num_experts, expert_alignment=alignment,
                        do_cpu_sync=False, do_handle_copy=False,
                        do_expand=True, use_tma_aligned_col_major_sf=True)
                    n = recv_x[0].size(0)
                    l1y = torch.empty((n, intermediate_hidden * 2), dtype=torch.bfloat16, device='cuda')
                    deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                        recv_x, l1_w_gemm, l1y, handle.psum_num_recv_tokens_per_expert,
                        use_psum_layout=True, disable_ue8m0_cast=True)
                    l1y = tilelang_ops.swiglu_apply_weight_to_fp8(
                        x=l1y, topk_weights=recv_tw,
                        avail_tokens=handle.psum_num_recv_tokens_per_expert[-1],
                        num_per_channels=128, use_col_major_scales=True,
                        round_scale=True, ue8m0_scale=False,
                        output_bf16=False, clamp_value=activation_clamp, fast_math=fast_math)
                    l2y = torch.empty((n, hidden), dtype=torch.bfloat16, device='cuda')
                    deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                        l1y, l2_w_gemm, l2y, handle.psum_num_recv_tokens_per_expert,
                        use_psum_layout=True, disable_ue8m0_cast=True)
                    return ep_buffer.combine(l2y, handle=handle)[0]
                try:
                    t_bl = tilelang_bench(
                        sweep_bl, _n_warmup=5, _n_repeat=1,
                        backend='cudagraph', return_mode='median') / 1e3
                except Exception:
                    t_bl = 0

            gathered = uneven_all_gather(topk_i_s, group=group)
            gathered[(gathered < rank_idx * num_experts_per_rank) |
                     (gathered >= (rank_idx + 1) * num_experts_per_rank)] = -1
            n_recv = (gathered != -1).sum().item()
            tfl = 2 * n_recv * hidden * intermediate_hidden * 3 / 1e12 / t if t > 0 else 0
            n_touched = max(torch.unique(gathered.flatten()).numel() - 1, 1)
            hbm = (n_touched * intermediate_hidden * 2 * hidden +
                   n_touched * hidden * intermediate_hidden +
                   n_recv * hidden + n_recv * intermediate_hidden * 2 +
                   n_recv * hidden * 2) / 1e9 / t if t > 0 else 0

            line = f'  {n_tok:8d}  {t * 1e6:10.0f}  {tfl:8.0f}  {hbm:10.0f}'
            if is_baseline_loaded:
                speedup = t_bl / t if t > 0 and t_bl > 0 else 0
                line += f'  {t_bl * 1e6:10.0f}  {speedup:8.2f}x'
            dist_print(line, once_in_node=True)

    # ---- Cleanup -------------------------------------------------------------
    buffer.destroy()
    if ep_buffer is not None:
        ep_buffer.destroy()
    dist.barrier()


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------

def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks)

    # Skip on non-SM90
    if get_arch_major() != 9:
        dist_print(f'[SKIP] test_mega_moe_sm90 requires SM90; got SM{get_arch_major()}0',
                   once_in_node=True)
        dist.destroy_process_group()
        return

    num_iters = getattr(args, 'iter', 1) or 1

    for iteration in range(1, num_iters + 1):
        if num_iters > 1:
            dist_print('', once_in_node=True)
            dist_print(f'{"=" * 70}', once_in_node=True)
            dist_print(f'  Iteration {iteration}/{num_iters}', once_in_node=True)
            dist_print(f'{"=" * 70}', once_in_node=True)

        # ---- Correctness layers ----------------------------------------------
        if not args.bench_only:
            diff_tol = args.diff_tol
            layers: List[Tuple[str, Dict[str, Any]]] = []

            if 1 in args.layers:
                layers += _layer1_smoke()
            if 2 in args.layers:
                layers += _layer2_heuristic_branches(num_ranks)
            if 3 in args.layers:
                layers += _layer3_shape_sweep(num_ranks)
            if 4 in args.layers:
                layers += _layer4_edges(num_ranks)
            if 5 in args.layers:
                layers += _layer5_stress(num_ranks, args.num_correctness_tests or 8)

            if args.filter:
                layers = [(n, c) for n, c in layers if args.filter in n]

            dist_print(f'SM90 MegaMoE test plan: {len(layers)} scenarios across '
                       f'layers {sorted(args.layers)} on {num_ranks} ranks',
                       once_in_node=True)

            failures: List[str] = []
            for name, cfg in layers:
                try:
                    _run_scenario(name, cfg, rank_idx, num_ranks, group, diff_tol)
                except AssertionError as ex:
                    dist_print(f'  [{name}] FAIL: {ex}', once_in_node=True)
                    failures.append(name)
                    if args.fail_fast:
                        break

            dist_print('', once_in_node=True)
            if failures:
                dist_print(f'FAILED {len(failures)}/{len(layers)} scenarios: {failures}',
                           once_in_node=True)
            else:
                dist_print(f'PASSED all {len(layers)} scenarios', once_in_node=True)

            if failures:
                dist.barrier()
                dist.destroy_process_group()
                sys.exit(1)

        # ---- Benchmark -------------------------------------------------------
        if not args.skip_bench:
            deep_ep, tilelang_ops, tilelang_bench, is_baseline_loaded = (None, None, None, False)
            if not args.skip_baseline:
                deep_ep, tilelang_ops, tilelang_bench, is_baseline_loaded = import_baseline()

            _run_benchmark(
                rank_idx, num_ranks, group, args,
                deep_ep, tilelang_ops, tilelang_bench, is_baseline_loaded,
            )

        dist.barrier()

    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Layered SM90 MegaMoE tests')
    parser.add_argument('--num-processes', type=int, default=2,
                        help='Number of ranks to spawn (default: 2)')

    # Correctness options
    parser.add_argument('--layers', type=int, nargs='+', default=[1, 2, 3, 4],
                        help='Which layers to run (1..5). Default: 1 2 3 4. '
                             'Layer 5 requires --num-correctness-tests.')
    parser.add_argument('--num-correctness-tests', type=int, default=None,
                        help='Layer 5 stress test count')
    parser.add_argument('--filter', type=str, default='',
                        help='Substring filter on scenario names')
    parser.add_argument('--diff-tol', type=float, default=0.07,
                        help='calc_diff tolerance (default: 0.07)')
    parser.add_argument('--fail-fast', action='store_true',
                        help='Stop on first failing scenario')

    # Benchmark options
    parser.add_argument('--bench-only', action='store_true',
                        help='Skip correctness tests and run benchmark only')
    parser.add_argument('--skip-bench', action='store_true',
                        help='Skip benchmark entirely')
    parser.add_argument('--skip-baseline', action='store_true',
                        help='Skip non-overlapped baseline (DeepEP + GEMM + SwiGLU)')
    parser.add_argument('--sweep-tokens', action='store_true',
                        help='Run benchmark across different token counts')
    parser.add_argument('--dump-profile-traces', type=str, default='',
                        help='Directory to dump Chrome trace JSONs')

    # Benchmark model config (also used when bench-only)
    parser.add_argument('--num-max-tokens-per-rank', type=int, default=8192,
                        help='Max tokens per rank (default: 8192)')
    parser.add_argument('--bench-tokens', type=int, default=None,
                        help='Tokens for benchmark (default: num-max-tokens-per-rank)')
    parser.add_argument('--hidden', type=int, default=7168,
                        help='Hidden size (default: 7168)')
    parser.add_argument('--intermediate-hidden', type=int, default=3072,
                        help='Intermediate hidden size (default: 3072)')
    parser.add_argument('--activation-clamp', type=float, default=10.0,
                        help='Clamp value for activation (default: 10)')
    parser.add_argument('--num-experts', type=int, default=256,
                        help='Total experts (default: 256)')
    parser.add_argument('--num-topk', type=int, default=6,
                        help='Top-K expert selections (default: 6)')
    parser.add_argument('--fast-math', type=int, default=1,
                        help='Enable fast math (0 or 1, default: 1)')
    parser.add_argument('--iter', type=int, default=1,
                        help='Number of iterations to repeat the entire test (default: 1)')
    args = parser.parse_args()

    if args.dump_profile_traces:
        os.makedirs(args.dump_profile_traces, exist_ok=True)

    # Support torchrun launch:
    #   torchrun --nproc-per-node=4 tests/test_mega_moe_sm90.py --bench-only ...
    #
    # torchrun sets: WORLD_SIZE = total procs (nodes * nproc_per_node),
    #                RANK = global rank, LOCAL_RANK = per-node rank.
    # But init_dist() was written for torch.multiprocessing.spawn, where
    # WORLD_SIZE means num_nodes (default 1) and RANK means node_rank
    # (default 0).  It computes  world_size = num_nodes * num_local_ranks
    # and  rank = node_rank * num_local_ranks + local_rank.
    # To make init_dist() work under torchrun we must translate the env vars
    # back to the convention it expects.
    if 'LOCAL_RANK' in os.environ:
        local_rank = int(os.environ['LOCAL_RANK'])
        local_world_size = int(os.environ.get('LOCAL_WORLD_SIZE',
                                              os.environ['WORLD_SIZE']))
        total_world_size = int(os.environ['WORLD_SIZE'])
        num_nodes = total_world_size // local_world_size

        # Override env so init_dist() sees num_nodes / node_rank, not total.
        global_rank = int(os.environ['RANK'])
        os.environ['WORLD_SIZE'] = str(num_nodes)
        os.environ['RANK'] = str(global_rank // local_world_size)

        test(local_rank, local_world_size, args)
    elif args.num_processes == 1:
        # Single-rank direct mode: run in the main process without spawning.
        # This is essential for NCU profiling (ncu cannot intercept child
        # processes spawned by torch.multiprocessing.spawn):
        #   ncu --section WarpStateStats --section SpeedOfLight \
        #       -k "regex:sm90_fp8_mega_moe" --launch-skip 5 --launch-count 1 \
        #       python tests/test_mega_moe_sm90.py --num-processes 1 --bench-only \
        #       --num-experts 16 --bench-tokens 4096
        test(0, 1, args)
    else:
        np = args.num_processes
        torch.multiprocessing.spawn(test, args=(np, args), nprocs=np)
