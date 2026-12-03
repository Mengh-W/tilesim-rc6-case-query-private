"""A2 FFN FP16 performance branch: host MNK/UB rules and KernelTiling."""
from core.common.entity import MemLoc


def ceildiv(a, b):
    return (a + b - 1) // b


def align(a, b):
    return ceildiv(a, b) * b


def kernel_tiling(m, n, base_m, base_n, cores):
    """Port of ffn_kernel.h:303-351, including tie-breaking order."""
    max_n, max_m = ceildiv(n, base_n), ceildiv(m, base_m)
    cur_n = min(max_n, cores)
    cur_m = min(max_m, cores // cur_n)
    sn = align(ceildiv(n, cur_n), base_n)
    sm = min(max(align(ceildiv(m, cur_m), 16), base_m), m)
    result = dict(single_m=sm, single_n=sn, blocks_m=ceildiv(m, sm), blocks_n=ceildiv(n, sn))
    if cur_n * cur_m <= cores // 2:
        return result
    best = sm * sn
    while cur_n > 1:
        cur_n = min(cur_n - 1, ceildiv(n, sn + base_n))
        sn = align(ceildiv(n, cur_n), base_n)
        cur_n = ceildiv(n, sn)
        cur_m = min(cores // cur_n, max_m)
        if cur_n * cur_m <= cores // 2:
            break
        sm = min(max(align(ceildiv(m, cur_m), 16), base_m), m)
        cur_m = ceildiv(m, sm)
        area, blocks = sm * sn, cur_m * cur_n
        prev_blocks = result["blocks_m"] * result["blocks_n"]
        if area < best or (area == best and (
            blocks < prev_blocks or (blocks == prev_blocks and sm + sn < result["single_m"] + result["single_n"])
        )):
            result = dict(single_m=sm, single_n=sn, blocks_m=cur_m, blocks_n=cur_n)
            best = area
    return result


def make_tiling(m, hidden, intermediate, arc):
    # FFNTiling subtracts the 32-byte expert-token buffer even for expertNum=1.
    ub = int(arc.local_mem[MemLoc.UB]) - 32
    ub_cal = ub // 8 // 4096 * 4096
    ub_rest = (ub - ub_cal * 4) // 32 * 32
    bn = 256
    bk = int(arc.local_mem[MemLoc.L0B]) // 2 // (bn * 2) // 16 * 16
    bm = min(int(arc.local_mem[MemLoc.L0A]) // 2 // (bk * 2),
             int(arc.local_mem[MemLoc.L0C]) // (bn * 4))
    bm = 16 if m <= 16 else 64 if m <= 64 else bm // 16 * 16
    vm = ub_cal // bn // 16 * 16
    vm = next(i * 16 for i in range(vm // 16, 0, -1) if (bm // 16) % i == 0)
    ka = (160 * 1024 // 2) // (bm * bk * 2)
    kb = (128 * 1024) // (bn * bk * 2)
    if ka > kb:
        ka = ka // kb * kb
    elif kb > ka:
        kb = kb // ka * ka
    cores = int(arc.core_config.cube_core_num)
    mm1 = kernel_tiling(m, intermediate, bm, bn, cores)
    mm2 = kernel_tiling(m, hidden, bm, bn, cores)
    mm1_min = kernel_tiling(bm, intermediate, bm, bn, cores)
    mm2_min = kernel_tiling(bm, hidden, bm, bn, cores)
    used = lambda t: t["blocks_m"] * t["blocks_n"]
    wait = used(mm2_min) < max(used(mm1), used(mm1_min))
    tail_n = hidden - (mm2["blocks_n"] - 1) * mm2["single_n"]
    shift = not wait and hidden > mm2["single_n"] and ceildiv(mm2["single_n"], 64) > ceildiv(tail_n, 64)
    contiguous = intermediate <= mm1["single_n"] and ub_cal > intermediate
    return dict(base_m=bm, base_n=bn, base_k=bk, step_ka=ka, step_kb=kb,
                vector_m=ub_cal // intermediate if contiguous else vm,
                vector_n=intermediate if contiguous else bn, contiguous_activation=contiguous,
                wait_iterate_all=wait, shift_mm2_tail=shift, ub_cal_size=ub_cal, tmp_bytes=ub_rest,
                mm1=mm1, mm2=mm2, launch_aic=cores, launch_aiv=cores)
