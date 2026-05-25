"""Benchmark Triton-distributed's fused MoE megakernel for comparison with
DeepGEMM SM90 fp8_mega_moe.

This script exercises the same MoE FFN pipeline that ``test_mega_moe_sm90.py``
does for DeepGEMM, but uses Triton-distributed's megakernel implementation:
    mega_dispatch_group_gemm  (Dispatch + FC1 BF16 GEMM)
    swiglu_forward            (SwiGLU activation)
    mega_group_gemm_combine   (FC2 BF16 GEMM + Combine)

Usage (from DeepGEMM repo root):
    python tests/bench_triton_dist_mega_moe.py --num-processes 8 --sweep-tokens

Default model config matches DeepSeekV3 / test_mega_moe_sm90.py:
    hidden=7168, intermediate_hidden=3072, experts=256, topk=6
"""

import argparse
import math
import os
import random
import subprocess
import sys
import time
import torch
import torch.distributed as dist
from typing import Tuple, List, Dict, Any

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Auto-locate Triton-distributed
TRITON_DIST_ROOT = os.environ.get(
    'TRITON_DIST_ROOT',
    os.path.join(os.path.dirname(REPO_ROOT), 'Triton-distributed'))
TRITON_DIST_PYTHON = os.path.join(TRITON_DIST_ROOT, 'python')
if os.path.isdir(TRITON_DIST_PYTHON) and TRITON_DIST_PYTHON not in sys.path:
    sys.path.insert(0, TRITON_DIST_PYTHON)


# ---------------------------------------------------------------------------
# Auto-configure NVSHMEM environment
# ---------------------------------------------------------------------------
def _auto_configure_nvshmem():
    """Set NVSHMEM env vars if not already set. Detects nvshmem from pip."""
    # Find NVSHMEM_HOME
    if 'NVSHMEM_HOME' not in os.environ:
        # Try python package first
        try:
            import nvidia.nvshmem
            import pathlib
            nvshmem_home = str(pathlib.Path(nvidia.nvshmem.__path__[0]))
            os.environ['NVSHMEM_HOME'] = nvshmem_home
        except ImportError:
            pass

        if 'NVSHMEM_HOME' not in os.environ:
            try:
                import nvshmem
                import pathlib
                nvshmem_home = str(pathlib.Path(nvshmem.__path__[0]))
                os.environ['NVSHMEM_HOME'] = nvshmem_home
            except ImportError:
                pass

        if 'NVSHMEM_HOME' not in os.environ:
            # Try ldconfig
            try:
                out = subprocess.check_output(
                    ['ldconfig', '-p'], text=True, stderr=subprocess.DEVNULL)
                for line in out.splitlines():
                    if 'libnvshmem_host' in line:
                        path = line.strip().split()[-1]
                        os.environ['NVSHMEM_HOME'] = os.path.dirname(os.path.dirname(path))
                        break
            except Exception:
                pass

    nvshmem_home = os.environ.get('NVSHMEM_HOME', '')
    if nvshmem_home:
        lib_path = os.path.join(nvshmem_home, 'lib')
        ld = os.environ.get('LD_LIBRARY_PATH', '')
        if lib_path not in ld:
            os.environ['LD_LIBRARY_PATH'] = f'{lib_path}:{ld}' if ld else lib_path

    # Set defaults for single-node operation
    os.environ.setdefault('NVSHMEM_SYMMETRIC_SIZE', '2000000000')
    os.environ.setdefault('NVSHMEM_DISABLE_CUDA_VMM', '1')
    os.environ.setdefault('NVSHMEM_BOOTSTRAP', 'UID')
    os.environ.setdefault('NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME', 'lo')
    os.environ.setdefault('NVSHMEM_BOOTSTRAP_UID_SOCK_FAMILY', 'AF_INET')
    os.environ.setdefault('CUDA_DEVICE_MAX_CONNECTIONS', '1')


def dist_print(msg='', once_in_node=True):
    """Print from rank 0 only."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    if once_in_node and rank != 0:
        return
    print(f'{msg}', flush=True)


# ---------------------------------------------------------------------------
# init_dist: same pattern as test_mega_moe_sm90.py
# ---------------------------------------------------------------------------
def init_dist(local_rank, num_local_ranks):
    """Initialize distributed (matching DeepGEMM's init_dist convention)."""
    torch.cuda.set_device(local_rank)

    num_nodes = int(os.environ.get('WORLD_SIZE', 1))
    node_rank = int(os.environ.get('RANK', 0))
    world_size = num_nodes * num_local_ranks
    rank = node_rank * num_local_ranks + local_rank

    os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
    os.environ.setdefault('MASTER_PORT', '29500')

    dist.init_process_group(
        backend='nccl',
        world_size=world_size,
        rank=rank,
    )
    return rank, world_size, dist.group.WORLD


# ---------------------------------------------------------------------------
# Benchmark helpers
# ---------------------------------------------------------------------------
def bench_fn(fn, warmup=5, repeat=20, barrier_fn=None):
    """CUDA-event based benchmarking. Returns median time in seconds."""
    stream = torch.cuda.current_stream()
    for _ in range(warmup):
        fn()
    if barrier_fn:
        barrier_fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(repeat):
        if barrier_fn:
            barrier_fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        fn()
        end.record(stream)
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / 1000.0)  # ms -> s

    times.sort()
    return times[len(times) // 2]


def bench_fn_phased(fn, warmup=3, repeat=5, barrier_fn=None):
    """Benchmark returning per-phase timings dict. fn() must return {name: ms}."""
    for _ in range(warmup):
        fn()
    if barrier_fn:
        barrier_fn()
    torch.cuda.synchronize()

    all_times = []
    for _ in range(repeat):
        if barrier_fn:
            barrier_fn()
        torch.cuda.synchronize()
        times = fn()
        all_times.append(times)

    avg = {}
    for k in all_times[0]:
        avg[k] = sum(t[k] for t in all_times) / len(all_times)
    return avg


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------
def run_benchmark(rank_idx: int, num_ranks: int, group: dist.ProcessGroup,
                  args: argparse.Namespace):
    import triton
    from triton_dist.kernels.nvidia.group_gemm import (
        GROUP_GEMM_BLOCK_SIZE_M,
        build_block_row_idx_info_kernel,
    )
    from triton_dist.kernels.nvidia.swiglu import swiglu_forward
    from triton_dist.function.nvidia.common import (
        init_triton_dist_ep_op,
        init_triton_dist_ep_ctx,
        deinit_triton_dist_ep_op,
        get_moe_optim_config,
        get_triton_dist_moe_profile_enabled,
    )

    num_max = args.num_max_tokens_per_rank
    num_tokens = args.bench_tokens or num_max
    hidden = args.hidden
    intermediate_hidden = args.intermediate_hidden
    num_experts = args.num_experts
    num_topk = args.num_topk
    num_experts_per_rank = num_experts // num_ranks

    dist_print('', once_in_node=True)
    dist_print('=' * 70, once_in_node=True)
    dist_print('Triton-distributed MegaMoE Benchmark', once_in_node=True)
    dist_print('=' * 70, once_in_node=True)
    dist_print(f'  Ranks:              {num_ranks}', once_in_node=True)
    dist_print(f'  Tokens:             {num_tokens}/{num_max}', once_in_node=True)
    dist_print(f'  Hidden:             {hidden}', once_in_node=True)
    dist_print(f'  Intermediate:       {intermediate_hidden}', once_in_node=True)
    dist_print(f'  Experts:            {num_topk}/{num_experts} (local: {num_experts_per_rank})',
               once_in_node=True)
    dist_print(f'  Dtype:              BF16 GEMM', once_in_node=True)
    dist_print('', once_in_node=True)

    torch.manual_seed(rank_idx * 1000 + 42)
    random.seed(rank_idx * 1000 + 42)

    # ---- Initialize Triton-distributed EP operator ---------------------------
    dist_print('  Initializing triton_dist EP operator...', once_in_node=True)
    init_triton_dist_ep_op(
        ep_group=group,
        max_tokens_per_rank=num_max,
        hidden_size=hidden,
        topk=num_topk,
        ep_rank=rank_idx,
        num_experts=num_experts,
        ep_size=num_ranks,
        dtype=torch.bfloat16,
        weight_dtype=torch.float32,
        num_sm=8,
        sm_margin=0,
        num_buffers=1,
        capacity=4.0,
        ep_implementation="mega",
    )
    dist.barrier(group)
    dist_print('  EP operator initialized.', once_in_node=True)

    # ---- Create inputs -------------------------------------------------------
    x_bf = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
    fc1_w = torch.randn(
        (num_experts_per_rank, intermediate_hidden * 2, hidden),
        dtype=torch.bfloat16, device='cuda') * 0.05
    fc2_w = torch.randn(
        (num_experts_per_rank, hidden, intermediate_hidden),
        dtype=torch.bfloat16, device='cuda') * 0.05

    scores = torch.randn((num_tokens, num_experts), dtype=torch.float, device='cuda')
    topk_w, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)

    optim_config = get_moe_optim_config(use_mega=True)

    # ---- Full forward pass ---------------------------------------------------
    def run_fused():
        ctx = init_triton_dist_ep_ctx(group, num_topk, num_experts, ep_implementation="mega")

        local_scatter_indices = (topk_idx.flatten().argsort(stable=True).argsort().int().view(topk_idx.shape))
        layout = ctx.ep_op.preprocess(topk_idx, None, local_scatter_indices)
        splits = layout.recv_buf_tokens_per_expert[rank_idx]

        build_block_row_idx_info_kernel[(optim_config.num_build_sms,)](
            splits, ctx.split_size_cum_per_expert, ctx.expert_ids,
            ctx.split_size_cum, ctx.tile_num, ctx.tile_num_cum,
            ctx.expert_tile_offset, ctx.num_tiles_total,
            num_experts_per_rank, triton.next_power_of_2(num_experts_per_rank),
            GROUP_GEMM_BLOCK_SIZE_M, optim_config.num_build_sms)

        _, weight_buf, layout_out, fc1_out = ctx.ep_op.mega_dispatch_group_gemm(
            input=x_bf, exp_indices=topk_idx, ep_a2a_layout_desc=layout,
            gemm_weight=fc1_w, gemm_expert_ids=ctx.expert_ids,
            gemm_split_size=splits, gemm_split_size_cum=ctx.split_size_cum,
            gemm_tile_num=ctx.tile_num, gemm_tile_num_cum=ctx.tile_num_cum,
            gemm_num_tiles_total=ctx.num_tiles_total,
            gemm_expert_offs=ctx.split_size_cum_per_expert,
            weight=topk_w, with_cpy_flag=True, comm_buffer_id=0,
            optional_sm=optim_config.num_dispatch_sms,
            num_tail_sms=optim_config.num_tail_sms_in_dispatch,
            gemm_input_reduce_last_dim=True, gemm_weight_reduce_last_dim=True,
            gemm_output_data=None,
            gemm_BLOCK_SIZE_N=ctx.ep_op.FWD_GEMM_BLOCK_SIZE_N,
            gemm_BLOCK_SIZE_K=64, gemm_GROUP_SIZE_M=1, gemm_num_stages=3,
            use_block_wise_barrier=optim_config.dispatch_use_block_wise_barrier,
            num_warps=optim_config.num_dispatch_warps, enable_profiler=False)

        swiglu_out, _ = swiglu_forward(fc1_out, scale=weight_buf.view(-1))

        return ctx.ep_op.mega_group_gemm_combine(
            gemm_input_data=swiglu_out, gemm_weight=fc2_w,
            gemm_expert_ids=ctx.expert_ids, gemm_split_size=splits,
            gemm_split_size_cum=ctx.split_size_cum,
            gemm_tile_num=ctx.tile_num, gemm_tile_num_cum=ctx.tile_num_cum,
            gemm_num_tiles_total=ctx.num_tiles_total,
            ep_a2a_layout_desc=layout_out,
            gemm_input_reduce_last_dim=True, gemm_weight_reduce_last_dim=True,
            gemm_BLOCK_SIZE_N=ctx.ep_op.FWD_GEMM_BLOCK_SIZE_N,
            gemm_BLOCK_SIZE_K=64, gemm_GROUP_SIZE_M=1, gemm_num_stages=3,
            gate_input=None, cp_flag=False, combine_output=None, output_gate=None,
            optional_sm=optim_config.num_combine_sms,
            num_reduce_sms=optim_config.num_reduce_sms_in_combine,
            optional_signal_tensor=None, num_warps=optim_config.num_combine_warps,
            combine_mode="fuse_scatter", enable_profiler=False)

    # ---- Phased forward for breakdown ----------------------------------------
    def run_phased():
        s = torch.cuda.current_stream()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

        ctx = init_triton_dist_ep_ctx(group, num_topk, num_experts, ep_implementation="mega")
        local_scatter_indices = (topk_idx.flatten().argsort(stable=True).argsort().int().view(topk_idx.shape))
        layout = ctx.ep_op.preprocess(topk_idx, None, local_scatter_indices)
        splits = layout.recv_buf_tokens_per_expert[rank_idx]

        build_block_row_idx_info_kernel[(optim_config.num_build_sms,)](
            splits, ctx.split_size_cum_per_expert, ctx.expert_ids,
            ctx.split_size_cum, ctx.tile_num, ctx.tile_num_cum,
            ctx.expert_tile_offset, ctx.num_tiles_total,
            num_experts_per_rank, triton.next_power_of_2(num_experts_per_rank),
            GROUP_GEMM_BLOCK_SIZE_M, optim_config.num_build_sms)

        events[0].record(s)

        _, weight_buf, layout_out, fc1_out = ctx.ep_op.mega_dispatch_group_gemm(
            input=x_bf, exp_indices=topk_idx, ep_a2a_layout_desc=layout,
            gemm_weight=fc1_w, gemm_expert_ids=ctx.expert_ids,
            gemm_split_size=splits, gemm_split_size_cum=ctx.split_size_cum,
            gemm_tile_num=ctx.tile_num, gemm_tile_num_cum=ctx.tile_num_cum,
            gemm_num_tiles_total=ctx.num_tiles_total,
            gemm_expert_offs=ctx.split_size_cum_per_expert,
            weight=topk_w, with_cpy_flag=True, comm_buffer_id=0,
            optional_sm=optim_config.num_dispatch_sms,
            num_tail_sms=optim_config.num_tail_sms_in_dispatch,
            gemm_input_reduce_last_dim=True, gemm_weight_reduce_last_dim=True,
            gemm_output_data=None,
            gemm_BLOCK_SIZE_N=ctx.ep_op.FWD_GEMM_BLOCK_SIZE_N,
            gemm_BLOCK_SIZE_K=64, gemm_GROUP_SIZE_M=1, gemm_num_stages=3,
            use_block_wise_barrier=optim_config.dispatch_use_block_wise_barrier,
            num_warps=optim_config.num_dispatch_warps, enable_profiler=False)

        events[1].record(s)

        swiglu_out, _ = swiglu_forward(fc1_out, scale=weight_buf.view(-1))

        events[2].record(s)

        ctx.ep_op.mega_group_gemm_combine(
            gemm_input_data=swiglu_out, gemm_weight=fc2_w,
            gemm_expert_ids=ctx.expert_ids, gemm_split_size=splits,
            gemm_split_size_cum=ctx.split_size_cum,
            gemm_tile_num=ctx.tile_num, gemm_tile_num_cum=ctx.tile_num_cum,
            gemm_num_tiles_total=ctx.num_tiles_total,
            ep_a2a_layout_desc=layout_out,
            gemm_input_reduce_last_dim=True, gemm_weight_reduce_last_dim=True,
            gemm_BLOCK_SIZE_N=ctx.ep_op.FWD_GEMM_BLOCK_SIZE_N,
            gemm_BLOCK_SIZE_K=64, gemm_GROUP_SIZE_M=1, gemm_num_stages=3,
            gate_input=None, cp_flag=False, combine_output=None, output_gate=None,
            optional_sm=optim_config.num_combine_sms,
            num_reduce_sms=optim_config.num_reduce_sms_in_combine,
            optional_signal_tensor=None, num_warps=optim_config.num_combine_warps,
            combine_mode="fuse_scatter", enable_profiler=False)

        events[3].record(s)
        s.synchronize()
        names = ['dispatch+FC1', 'SwiGLU', 'FC2+Combine']
        times = {names[i]: events[i].elapsed_time(events[i + 1]) for i in range(3)}
        times['total'] = events[0].elapsed_time(events[3])
        return times

    # ---- Warmup --------------------------------------------------------------
    dist_print('  Warming up (JIT-compiling Triton kernels, may take a while)...',
               once_in_node=True)
    for _ in range(3):
        run_fused()
    dist.barrier(group)
    torch.cuda.synchronize()
    dist_print('  Warmup done.', once_in_node=True)
    dist_print('', once_in_node=True)

    # ---- Benchmark: overall --------------------------------------------------
    t_total = bench_fn(run_fused, warmup=5, repeat=20,
                       barrier_fn=lambda: dist.barrier(group))

    # ---- Benchmark: per-phase breakdown --------------------------------------
    dist_print('Per-Phase Breakdown (avg of 5 runs):', once_in_node=True)
    phase_avg = bench_fn_phased(run_phased, warmup=3, repeat=5,
                                barrier_fn=lambda: dist.barrier(group))
    total_ms = phase_avg['total']
    dist_print(f'  {"Phase":<18s}  {"Time(us)":>10s}  {"Pct":>6s}', once_in_node=True)
    dist_print(f'  {"-----":<18s}  {"---------":>10s}  {"---":>6s}', once_in_node=True)
    for phase in ['dispatch+FC1', 'SwiGLU', 'FC2+Combine']:
        t_ms = phase_avg[phase]
        pct = t_ms / total_ms * 100 if total_ms > 0 else 0
        dist_print(f'  {phase:<18s}  {t_ms * 1000:10.0f}  {pct:5.1f}%', once_in_node=True)
    dist_print(f'  {"total":<18s}  {total_ms * 1000:10.0f}  100.0%', once_in_node=True)
    dist_print('', once_in_node=True)

    # ---- Metrics (same formula as test_mega_moe_sm90.py) ---------------------
    all_topk_idx = [torch.empty_like(topk_idx) for _ in range(num_ranks)]
    dist.all_gather(all_topk_idx, topk_idx, group=group)
    gathered_topk_idx = torch.cat(all_topk_idx, dim=0)
    gathered_topk_idx[
        (gathered_topk_idx < rank_idx * num_experts_per_rank) |
        (gathered_topk_idx >= (rank_idx + 1) * num_experts_per_rank)
    ] = -1
    num_recv_tokens = (gathered_topk_idx != -1).sum().item()
    safe_div = lambda a, b: float('nan') if b == 0 else a / b

    tflops = safe_div(
        2 * num_recv_tokens * (hidden * intermediate_hidden * 3) / 1e12,
        t_total)

    num_touched_experts = torch.unique(gathered_topk_idx.flatten()).numel() - 1
    num_hbm_bytes = (
        num_touched_experts * intermediate_hidden * 2 * hidden * 2 +
        num_touched_experts * hidden * intermediate_hidden * 2 +
        num_recv_tokens * hidden * 2 +
        num_recv_tokens * intermediate_hidden * 2 +
        num_recv_tokens * intermediate_hidden * 2 +
        num_recv_tokens * hidden * 2 * 2
    )
    hbm_gbs = safe_div(num_hbm_bytes / 1e9, t_total)
    num_nvlink_bytes = num_recv_tokens * hidden * 2 * 3
    nvlink_gbs = safe_div(num_nvlink_bytes / 1e9, t_total)

    dist_print(
        f'  Rank {rank_idx:2d}/{num_ranks} | '
        f'{tflops:4.0f} TFLOPS | '
        f'HBM {hbm_gbs:4.0f} GB/s | '
        f'NVL {nvlink_gbs:3.0f} GB/s | '
        f'{t_total * 1e6:6.0f} us | '
        f'recv_tokens: {num_recv_tokens}')

    # ---- Token sweep ---------------------------------------------------------
    if args.sweep_tokens:
        dist_print('', once_in_node=True)
        dist_print('Token Sweep:', once_in_node=True)
        header = f'  {"Tokens":>8s}  {"Time(us)":>10s}  {"TFLOPS":>8s}  {"HBM GB/s":>10s}'
        dist_print(header, once_in_node=True)
        sep = f'  {"------":>8s}  {"---------":>10s}  {"------":>8s}  {"--------":>10s}'
        dist_print(sep, once_in_node=True)

        for n_tok in [1, 16, 64, 128, 256, 512, 1024, 2048, 4096, 8192]:
            if n_tok > num_max:
                break
            torch.manual_seed(rank_idx + 99)
            random.seed(rank_idx + 99)

            x_s = torch.randn((n_tok, hidden), dtype=torch.bfloat16, device='cuda')
            scores_s = torch.randn((n_tok, num_experts), dtype=torch.float, device='cuda')
            tw_s, ti_s = torch.topk(scores_s, num_topk, dim=-1, largest=True, sorted=False)

            def make_sweep_fn(_x=x_s, _tw=tw_s, _ti=ti_s):
                def fn():
                    ctx = init_triton_dist_ep_ctx(group, num_topk, num_experts, ep_implementation="mega")
                    lsi = (_ti.flatten().argsort(stable=True).argsort().int().view(_ti.shape))
                    layout = ctx.ep_op.preprocess(_ti, None, lsi)
                    sp = layout.recv_buf_tokens_per_expert[rank_idx]

                    build_block_row_idx_info_kernel[(optim_config.num_build_sms,)](
                        sp, ctx.split_size_cum_per_expert, ctx.expert_ids,
                        ctx.split_size_cum, ctx.tile_num, ctx.tile_num_cum,
                        ctx.expert_tile_offset, ctx.num_tiles_total,
                        num_experts_per_rank, triton.next_power_of_2(num_experts_per_rank),
                        GROUP_GEMM_BLOCK_SIZE_M, optim_config.num_build_sms)

                    _, wb, lo, fc1o = ctx.ep_op.mega_dispatch_group_gemm(
                        input=_x, exp_indices=_ti, ep_a2a_layout_desc=layout,
                        gemm_weight=fc1_w, gemm_expert_ids=ctx.expert_ids,
                        gemm_split_size=sp, gemm_split_size_cum=ctx.split_size_cum,
                        gemm_tile_num=ctx.tile_num, gemm_tile_num_cum=ctx.tile_num_cum,
                        gemm_num_tiles_total=ctx.num_tiles_total,
                        gemm_expert_offs=ctx.split_size_cum_per_expert,
                        weight=_tw, with_cpy_flag=True, comm_buffer_id=0,
                        optional_sm=optim_config.num_dispatch_sms,
                        num_tail_sms=optim_config.num_tail_sms_in_dispatch,
                        gemm_input_reduce_last_dim=True, gemm_weight_reduce_last_dim=True,
                        gemm_output_data=None,
                        gemm_BLOCK_SIZE_N=ctx.ep_op.FWD_GEMM_BLOCK_SIZE_N,
                        gemm_BLOCK_SIZE_K=64, gemm_GROUP_SIZE_M=1, gemm_num_stages=3,
                        use_block_wise_barrier=optim_config.dispatch_use_block_wise_barrier,
                        num_warps=optim_config.num_dispatch_warps, enable_profiler=False)

                    so, _ = swiglu_forward(fc1o, scale=wb.view(-1))

                    return ctx.ep_op.mega_group_gemm_combine(
                        gemm_input_data=so, gemm_weight=fc2_w,
                        gemm_expert_ids=ctx.expert_ids, gemm_split_size=sp,
                        gemm_split_size_cum=ctx.split_size_cum,
                        gemm_tile_num=ctx.tile_num, gemm_tile_num_cum=ctx.tile_num_cum,
                        gemm_num_tiles_total=ctx.num_tiles_total,
                        ep_a2a_layout_desc=lo,
                        gemm_input_reduce_last_dim=True, gemm_weight_reduce_last_dim=True,
                        gemm_BLOCK_SIZE_N=ctx.ep_op.FWD_GEMM_BLOCK_SIZE_N,
                        gemm_BLOCK_SIZE_K=64, gemm_GROUP_SIZE_M=1, gemm_num_stages=3,
                        gate_input=None, cp_flag=False, combine_output=None, output_gate=None,
                        optional_sm=optim_config.num_combine_sms,
                        num_reduce_sms=optim_config.num_reduce_sms_in_combine,
                        optional_signal_tensor=None, num_warps=optim_config.num_combine_warps,
                        combine_mode="fuse_scatter", enable_profiler=False)
                return fn

            t = bench_fn(make_sweep_fn(), warmup=3, repeat=10,
                         barrier_fn=lambda: dist.barrier(group))

            all_ti = [torch.empty_like(ti_s) for _ in range(num_ranks)]
            dist.all_gather(all_ti, ti_s, group=group)
            gathered = torch.cat(all_ti, dim=0)
            gathered[(gathered < rank_idx * num_experts_per_rank) |
                     (gathered >= (rank_idx + 1) * num_experts_per_rank)] = -1
            n_recv = (gathered != -1).sum().item()
            tfl = 2 * n_recv * hidden * intermediate_hidden * 3 / 1e12 / t if t > 0 else 0
            n_touched = max(torch.unique(gathered.flatten()).numel() - 1, 1)
            hbm = (n_touched * intermediate_hidden * 2 * hidden * 2 +
                   n_touched * hidden * intermediate_hidden * 2 +
                   n_recv * hidden * 2 + n_recv * intermediate_hidden * 2 * 2 +
                   n_recv * hidden * 2 * 2) / 1e9 / t if t > 0 else 0

            dist_print(f'  {n_tok:8d}  {t * 1e6:10.0f}  {tfl:8.0f}  {hbm:10.0f}',
                       once_in_node=True)

    # ---- Cleanup -------------------------------------------------------------
    deinit_triton_dist_ep_op(ep_implementation="mega")
    dist.barrier(group)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks)

    dist_print(f'Triton-distributed MegaMoE Benchmark  (world_size={num_ranks})',
               once_in_node=True)

    num_iters = getattr(args, 'iter', 1) or 1
    for iteration in range(1, num_iters + 1):
        if num_iters > 1:
            dist_print(f'\n{"=" * 70}', once_in_node=True)
            dist_print(f'  Iteration {iteration}/{num_iters}', once_in_node=True)
            dist_print(f'{"=" * 70}', once_in_node=True)
        run_benchmark(rank_idx, num_ranks, group, args)

    dist.destroy_process_group()


if __name__ == '__main__':
    _auto_configure_nvshmem()

    parser = argparse.ArgumentParser(
        description='Benchmark Triton-distributed fused MoE megakernel')
    parser.add_argument('--num-processes', type=int, default=2,
                        help='Number of ranks to spawn (default: 2)')

    # Model config (matching test_mega_moe_sm90.py defaults)
    parser.add_argument('--num-max-tokens-per-rank', type=int, default=8192)
    parser.add_argument('--bench-tokens', type=int, default=None)
    parser.add_argument('--hidden', type=int, default=7168)
    parser.add_argument('--intermediate-hidden', type=int, default=3072)
    parser.add_argument('--num-experts', type=int, default=256)
    parser.add_argument('--num-topk', type=int, default=6)

    # Benchmark options
    parser.add_argument('--sweep-tokens', action='store_true')
    parser.add_argument('--iter', type=int, default=1)
    args = parser.parse_args()

    np = args.num_processes
    torch.multiprocessing.spawn(test, args=(np, args), nprocs=np)
