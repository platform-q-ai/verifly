#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the VeriFly project
"""0-ULP bit-exactness verification and rotated-buffer cold-L2 CUDAGraph
benchmark suite for SM120 CUDA C++ fusion kernels.

Designed to stay < 200 MB peak VRAM so it can run safely inside a live container.
Usage:
    python3 verify_sm120_fusions.py [--section all|route|loop]
"""

import argparse
import gc
import torch

from vllm.models.inkling2.nvidia.ops.loop import (
    blend_rms_norm,
    e22_gain_forget,
    pair_rms_norm,
)
from vllm.models.inkling2.nvidia.ops.loop_sm120_cuda import (
    blend_rms_norm_cuda,
    e22_gain_forget_cuda,
    pair_rms_norm_cuda,
)
from vllm.models.inkling2.nvidia.ops.moe import (
    NUM_COUNTERS,
    get_active_tokens_buf,
    route,
)
from vllm.models.inkling2.nvidia.ops.route_sm120_cuda import route_cuda_nvfp4
from vllm.models.inkling2.nvidia.ops.trtllm_bmm import ExpertPlan

D = 2304
E = 128
TOPK = 8
INTER = 1152
RANK = 64


def bench_rotated_cg(fn_slot, n_slots: int, warmup: int = 3, iters: int = 30) -> float:
    for _ in range(warmup):
        for i in range(n_slots):
            fn_slot(i)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(n_slots):
            fn_slot(i)
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / (iters * n_slots)


def run_route(device: torch.device) -> None:
    print("\n================ 1. MOE ROUTE (M <= 32, NON-COOP PDL) ================")
    act_buf = get_active_tokens_buf(device)

    def verify_one(T: int, seed: int, use_pad: bool, active_t: int | None, mode: str, err_fma: bool) -> None:
        torch.manual_seed(seed)
        tile = 8 if T <= 8 else 16
        max_ctas = min(E, T * TOPK) if T <= tile else min(E + (T * TOPK) // tile, 144)
        plan = ExpertPlan(tile=tile, max_ctas=max_ctas, kernels=(0, 0))
        scale = [0.05, 0.5, 2.0, 8.0][seed % 4]
        x = (torch.randn(T, D, dtype=torch.bfloat16, device=device) * scale).contiguous()
        gw = (torch.randn(E, D, dtype=torch.bfloat16, device=device) * 0.1).contiguous()
        bias = torch.randn(E, dtype=torch.float32, device=device) * 0.5
        counters = torch.zeros(NUM_COUNTERS, dtype=torch.int32, device=device)
        counts = torch.zeros(E, dtype=torch.int32, device=device)
        ebounds = torch.tensor([0, E], dtype=torch.int32, device=device)
        w_amax = (torch.rand(E, dtype=torch.float32, device=device) * 5.0 + 0.1).contiguous()
        w_denom = torch.tensor(448.0, dtype=torch.float32, device=device)
        is_pad = None
        if use_pad:
            is_pad = torch.zeros(T, dtype=torch.bool, device=device)
            is_pad[-1] = True
            if T > 3:
                is_pad[1] = True

        if active_t is not None:
            act_buf.fill_(active_t)
            act_arg = act_buf
            ref_pad = is_pad.clone() if is_pad is not None else torch.zeros(T, dtype=torch.bool, device=device)
            ref_pad[active_t:] = True
        else:
            act_buf.fill_(65536)
            act_arg = None
            ref_pad = is_pad

        (ref_s2d, ref_gammas, ref_rows, ref_tiles), (ref_qv, ref_qs, ref_qrs) = route(
            x, gw, bias, counters, counts, TOPK, 8.0, ebounds, plan, w_amax, w_denom, ref_pad
        )
        c_s2d = torch.empty_like(ref_s2d)
        c_gammas = torch.empty_like(ref_gammas)
        c_rows = torch.empty_like(ref_rows)
        c_tiles = torch.empty_like(ref_tiles)
        c_qv = torch.empty_like(ref_qv)
        c_qs = torch.empty_like(ref_qs)
        c_qrs = torch.empty_like(ref_qrs)
        ok = route_cuda_nvfp4(
            x, gw, bias, ebounds, is_pad, act_arg, w_amax, w_denom,
            c_s2d, c_gammas, c_rows, c_tiles, c_qv, c_qs, c_qrs,
            8.0, E, tile, max_ctas, mode=mode, use_pdl=True, err_fma=err_fma,
        )
        assert ok
        torch.cuda.synchronize()

        nt_ref = int(ref_tiles[2 * max_ctas].item())
        assert torch.equal(ref_tiles[2 * max_ctas : 2 * max_ctas + 3], c_tiles[2 * max_ctas : 2 * max_ctas + 3])
        if nt_ref > 0:
            assert torch.equal(ref_tiles[:nt_ref], c_tiles[:nt_ref])
            assert torch.equal(ref_tiles[max_ctas : max_ctas + nt_ref], c_tiles[max_ctas : max_ctas + nt_ref])

        n_routed = int(ref_tiles[2 * max_ctas + 2].item())
        if T <= 16:
            assert torch.equal(ref_s2d, c_s2d), f"T={T} seed={seed}: src2dst"
            assert torch.equal(ref_rows[:n_routed], c_rows[:n_routed]), f"T={T} seed={seed}: rows"
            if n_routed > 0:
                ad = ref_rows[:n_routed].long()
                assert torch.equal(ref_gammas[ad], c_gammas[ad]), f"T={T} seed={seed}: gammas"
                assert torch.equal(ref_qrs[ad], c_qrs[ad]), f"T={T} seed={seed}: qrs"
                assert torch.equal(ref_qv[ad], c_qv[ad]), f"T={T} seed={seed}: qv"
                r = ad[:, None]
                c = torch.arange(144, device=device)[None, :]
                off = ((r // 8) * 36 + (c // 4)) * 32 + (r % 8) * 4 + (c % 4)
                assert torch.equal(ref_qs.view(torch.uint8).reshape(-1)[off], c_qs.view(torch.uint8).reshape(-1)[off])
        else:
            assert torch.equal(torch.sort(ref_rows[:n_routed]).values, torch.sort(c_rows[:n_routed]).values)
            ref_s2d_h = ref_s2d.cpu().tolist()
            c_s2d_h = c_s2d.cpu().tolist()
            rqsf = ref_qs.view(torch.uint8).reshape(-1)
            cqsf = c_qs.view(torch.uint8).reshape(-1)
            cols = torch.arange(144, device=device)
            for idx in range(T * TOPK):
                rd, cd = ref_s2d_h[idx], c_s2d_h[idx]
                assert (rd < 0) == (cd < 0)
                if rd >= 0:
                    assert ref_tiles[rd // tile].item() == c_tiles[cd // tile].item()
                    assert ref_gammas[rd].item() == c_gammas[cd].item()
                    assert ref_qrs[rd].item() == c_qrs[cd].item()
                    assert torch.equal(ref_qv[rd], c_qv[cd])
                    roff = ((rd // 8) * 36 + (cols // 4)) * 32 + (rd % 8) * 4 + (cols % 4)
                    coff = ((cd // 8) * 36 + (cols // 4)) * 32 + (cd % 8) * 4 + (cols % 4)
                    assert torch.equal(rqsf[roff], cqsf[coff])

    for mode in ("2k", "3k"):
        for T in (1, 4, 8, 10, 16, 17, 24, 32):
            for seed in range(20):
                verify_one(T, seed, use_pad=(seed == 18), active_t=(max(1, T // 2) if seed == 19 else None), mode=mode, err_fma=(T > 16))
        verify_one(10, 100, False, 0, mode, False)
        verify_one(24, 101, False, 0, mode, True)
        print(f"  0-ULP PASS: route mode={mode} (20 seeds x all T + pad + ActiveTokens=0)")
    act_buf.fill_(65536)

    # Cold-L2 rotated benchmark: 192 slots x 576 KB = 110.6 MB > 96 MB L2
    n_slots = 192
    gws = [torch.randn(E, D, dtype=torch.bfloat16, device=device) for _ in range(n_slots)]
    biases = [torch.randn(E, dtype=torch.float32, device=device) for _ in range(n_slots)]
    counters = torch.zeros(NUM_COUNTERS, dtype=torch.int32, device=device)
    counts = torch.zeros(E, dtype=torch.int32, device=device)
    ebounds = torch.tensor([0, E], dtype=torch.int32, device=device)
    w_amax = torch.ones(E, dtype=torch.float32, device=device)
    w_denom = torch.tensor(448.0, dtype=torch.float32, device=device)
    for T in (1, 8, 10, 16, 17, 24, 32):
        tile = 8 if T <= 8 else 16
        max_ctas = min(E, T * TOPK) if T <= tile else min(E + (T * TOPK) // tile, 144)
        plan = ExpertPlan(tile=tile, max_ctas=max_ctas, kernels=(0, 0))
        xs = [torch.randn(T, D, dtype=torch.bfloat16, device=device) for _ in range(n_slots)]
        rows = plan.rows
        s2d = torch.empty(T * TOPK, dtype=torch.int32, device=device)
        gam = torch.empty(rows, dtype=torch.float32, device=device)
        rtd = torch.empty(T * TOPK, dtype=torch.int32, device=device)
        tls = torch.empty(2 * max_ctas + 3, dtype=torch.int32, device=device)
        qv = torch.empty((rows, D // 2), dtype=torch.uint8, device=device)
        qs = torch.empty((rows, D // 16), dtype=torch.float8_e4m3fn, device=device)
        qrs = torch.empty(rows, dtype=torch.float32, device=device)
        t_tri = bench_rotated_cg(lambda i: route(xs[i], gws[i], biases[i], counters, counts, TOPK, 8.0, ebounds, plan, w_amax, w_denom), n_slots)
        t_2k = bench_rotated_cg(lambda i: route_cuda_nvfp4(xs[i], gws[i], biases[i], ebounds, None, None, w_amax, w_denom, s2d, gam, rtd, tls, qv, qs, qrs, 8.0, E, tile, max_ctas, mode="2k", use_pdl=True), n_slots)
        t_3k = bench_rotated_cg(lambda i: route_cuda_nvfp4(xs[i], gws[i], biases[i], ebounds, None, None, w_amax, w_denom, s2d, gam, rtd, tls, qv, qs, qrs, 8.0, E, tile, max_ctas, mode="3k", use_pdl=True), n_slots)
        print(f"  T={T:2d}: Triton={t_tri:5.2f}us ({t_tri*48:5.1f}us/st) | CUDA-2k={t_2k:5.2f}us ({(t_tri-t_2k)*48:+6.1f}us/st) | CUDA-3k={t_3k:5.2f}us ({(t_tri-t_3k)*48:+6.1f}us/st)")
        del xs
    del gws, biases
    gc.collect()
    torch.cuda.empty_cache()



def run_loop(device: torch.device) -> None:
    print("\n================ 2. LOOP CONTROLLER (pair, gf, blend) ================")
    for T in (1, 4, 8, 10, 16, 24, 32):
        for S in (1, 3):
            for seed in range(5):
                torch.manual_seed(seed * 31 + T * 7 + S)
                dest = torch.randn(S, T, D, dtype=torch.float32, device=device)
                if S == 3 and seed == 4:
                    dest = dest[:1].expand(3, T, D)  # broadcast stride_dest_s = 0!
                msg = torch.randn(S, T, D, dtype=torch.float32, device=device)
                hid = torch.randn(S, T, RANK, dtype=torch.bfloat16, device=device)
                wgf = torch.randn(S, 2 * D, RANK, dtype=torch.bfloat16, device=device)
                gf = torch.randn(S, T, 2 * D, dtype=torch.float32, device=device)
                nw = torch.randn(S, D, dtype=torch.bfloat16, device=device)
                if S == 3 and seed == 4:
                    nw = nw[:1].expand(3, D)

                # pair_rms_norm
                for mr in (False, True):
                    rp = pair_rms_norm(dest, msg, msg_ready=mr)
                    cp = pair_rms_norm_cuda(dest, msg, msg_ready=mr, use_pdl=True)
                    assert cp is not None and torch.equal(rp, cp), f"pair mismatch T={T} S={S} mr={mr}"
                # e22_gain_forget
                if not (S == 1 and T == 1):
                    rg = e22_gain_forget(hid, wgf)
                    cg = e22_gain_forget_cuda(hid, wgf, use_pdl=True)
                    assert rg is not None and cg is not None and torch.equal(rg, cg), (
                        f"gf mismatch T={T} S={S} max_diff={(rg-cg).abs().max().item()}"
                    )
                # blend_rms_norm
                for pt in (True, False):
                    rb = blend_rms_norm(dest, msg, gf, nw, 1e-6, pre_tanh=pt)
                    cb = blend_rms_norm_cuda(dest, msg, gf, nw, 1e-6, pre_tanh=pt, use_pdl=True)
                    assert cb is not None and torch.equal(rb, cb), f"blend mismatch T={T} S={S} pt={pt}"
    print("  0-ULP PASS: pair_rms_norm, e22_gain_forget, blend_rms_norm (0 diffs across all S, T, broadcast, flags)!")

    # Cold-L2 rotated benchmark for W_gf (S=3: 1.77 MB/slot -> 64 slots = 113 MB > 96 MB L2!)
    for S, n_slots in ((3, 64), (1, 192)):
        wgfs = [torch.randn(S, 2 * D, RANK, dtype=torch.bfloat16, device=device) for _ in range(n_slots)]
        for T in (1, 10, 16, 24, 32):
            if S == 1 and T == 1:
                continue
            dest = torch.randn(S, T, D, dtype=torch.float32, device=device)
            msg = torch.randn(S, T, D, dtype=torch.float32, device=device)
            hid = torch.randn(S, T, RANK, dtype=torch.bfloat16, device=device)
            gf = torch.randn(S, T, 2 * D, dtype=torch.float32, device=device)
            nw = torch.randn(S, D, dtype=torch.bfloat16, device=device)
            tp_tri = bench_rotated_cg(lambda i: pair_rms_norm(dest, msg, True), 64)
            tp_cu = bench_rotated_cg(lambda i: pair_rms_norm_cuda(dest, msg, True, True), 64)
            tg_tri = bench_rotated_cg(lambda i: e22_gain_forget(hid, wgfs[i]), n_slots)
            tg_cu = bench_rotated_cg(lambda i: e22_gain_forget_cuda(hid, wgfs[i], True), n_slots)
            tb_tri = bench_rotated_cg(lambda i: blend_rms_norm(dest, msg, gf, nw, 1e-6, True), 64)
            tb_cu = bench_rotated_cg(lambda i: blend_rms_norm_cuda(dest, msg, gf, nw, 1e-6, True, True), 64)
            d24 = ((tp_tri - tp_cu) + (tg_tri - tg_cu) + (tb_tri - tb_cu)) * 24
            print(f"  S={S} T={T:2d}: pair {tp_tri:4.2f}->{tp_cu:4.2f} | gf(cold) {tg_tri:4.2f}->{tg_cu:4.2f} | blend {tb_tri:4.2f}->{tb_cu:4.2f} | 24x delta={d24:+6.1f}us")
        del wgfs
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    device = torch.device("cuda")
    if args.section in ("all", "route"):
        run_route(device)
    if args.section in ("all", "loop"):
        run_loop(device)


if __name__ == "__main__":
    main()
