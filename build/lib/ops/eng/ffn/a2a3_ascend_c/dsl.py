# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""A2 FFN: MM1 -> workspace -> Gelu -> global readiness -> MM2.

Transfers use Ascend C APIs. Pipes carry readiness only; no synthetic payload
copy is charged for SyncAll. Matmul staging follows baseMNK and stepKa/stepKb.
"""
from core.frontend.dsl import T

M, H, I, BM, BN, BK, KA, KB, VM, VN, CONTIG, TMP, SM1, SN1, DN1, SM2, SN2, DN2, P1, P2, F16, F32, U8 = T.define_symbol(23)


@T.prim_func
def ffn_ascend_c(
    X: T.Tensor((M, H), F16),
    W1: T.Tensor((H, I), F16),
    W2: T.Tensor((I, H), F16),
    Y: T.Tensor((M, H), F16),
):
    mm1_ws = T.QueuePipe("ffn_mm1_workspace", shape=(M, I), dtype=F16, capacity=P1, bind="same_cv_group")
    if P2 == 1:
        act_ws = T.QueuePipe("ffn_activation_workspace", shape=(M, I), dtype=F16,
                             capacity=1, producers=P1, bind="global")
    else:
        act_ws = T.BroadcastPipe("ffn_activation_workspace", shape=(M, I), dtype=F16,
                                 capacity=1, producers=P1, fanout=P2, bind="global")

    with T.task("matmul1", grid=(P1,), core_type="AIC") as (core,):
        ms = core // DN1 * SM1
        ns = core % DN1 * SN1
        mc = T.min(SM1, M - ms)
        nc = T.min(SN1, I - ns)
        a_l1 = T.alloc.l1((2 * BM, BK * KA), F16)
        b_l1 = T.alloc.l1((2 * BK * KB, BN), F16)
        acc = T.alloc.l0c((BM, BN), F32)
        a0 = T.alloc.l0a((2 * BM, BK), F16)
        b0 = T.alloc.l0b((2 * BK, BN), F16)
        for mi in T.serial(T.ceildiv(mc, BM)):
            rm = ms + mi * BM
            rows = T.min(BM, ms + mc - rm)
            for ni in T.serial(T.ceildiv(nc, BN)):
                cn = ns + ni * BN
                cols = T.min(BN, ns + nc - cn)
                for ki in T.serial(T.ceildiv(H, BK)):
                    kk = ki * BK
                    ksize = T.min(BK, H - kk)
                    if ki % KA == 0:
                        acount = T.min(BK * KA, H - kk)
                        T.compute.data_copy(X[rm:rm + rows, kk:kk + acount],
                            dst=a_l1[ki // KA % 2 * BM:ki // KA % 2 * BM + rows, 0:acount], overload="nd2nz",
                            nd_num=1, n_value=rows, d_value=acount, src_d_value=H,
                            dst_nz_c0_stride=T.ceildiv(rows, 16) * 16, dst_nz_n_stride=1)
                    if ki % KB == 0:
                        bcount = T.min(BK * KB, H - kk)
                        T.compute.data_copy(W1[kk:kk + bcount, cn:cn + cols],
                            dst=b_l1[ki // KB % 2 * BK * KB:ki // KB % 2 * BK * KB + bcount, 0:cols], overload="nd2nz",
                            nd_num=1, n_value=bcount, d_value=cols, src_d_value=I,
                            dst_nz_c0_stride=T.ceildiv(bcount, 16) * 16, dst_nz_n_stride=1)
                    T.compute.load_data(a_l1[ki // KA % 2 * BM:ki // KA % 2 * BM + rows, ki % KA * BK:ki % KA * BK + ksize],
                        dst=a0[ki % 2 * BM:ki % 2 * BM + rows, 0:ksize],
                        overload="3d_v2", is_set_fmatrix=(ki == 0), fmatrix_mode="LEFT",
                        l1_h=1, l1_w=T.ceildiv(rows, 16) * 16, pad_list=[0, 0, 0, 0],
                        params={"mExtension": T.ceildiv(rows, 16) * 16, "kExtension": T.ceildiv(ksize, 16) * 16,
                                "channelSize": BK * KA, "mStartPt": 0, "kStartPt": ki % KA * BK})
                    T.compute.load_data(b_l1[(ki // KB % 2 * KB + ki % KB) * BK:(ki // KB % 2 * KB + ki % KB) * BK + ksize, 0:cols],
                        dst=b0[ki % 2 * BK:ki % 2 * BK + ksize, 0:cols],
                        overload="3d_v2", is_set_fmatrix=(ki == 0), fmatrix_mode="RIGHT",
                        l1_h=1, l1_w=BK * KB, pad_list=[0, 0, 0, 0],
                        params={"mExtension": T.ceildiv(ksize, 16) * 16, "kExtension": T.ceildiv(cols, 16) * 16,
                                "channelSize": BN, "mStartPt": ki % KB * BK, "kStartPt": 0, "fMatrixCtrl": True})
                    T.compute.gemm(a0[ki % 2 * BM:ki % 2 * BM + rows, 0:ksize], b0[ki % 2 * BK:ki % 2 * BK + ksize, 0:cols], acc[0:rows, 0:cols], init=(ki == 0))
                T.compute.fixpipe(acc[0:rows, 0:cols], dst=mm1_ws[rm:rm + rows, cn:cn + cols],
                    format="ROW_MAJOR", m_size=rows, n_size=cols,
                    src_stride=T.ceildiv(rows, 16) * 16, dst_stride=I,
                    quant_pre="F322F16", nd_num=1, src_nd_stride=0, dst_nd_stride=0)
        mm1_ws.push(token=core)

    with T.task("activation", grid=(P1,), core_type="AIV") as (core,):
        mm1_ws.pop(token=core)
        ms = core // DN1 * SM1
        ns = core % DN1 * SN1
        mc = T.min(SM1, M - ms)
        nc = T.min(SN1, I - ns)
        temp = T.alloc.ub((1, TMP), U8)
        for vm in T.serial(T.ceildiv(mc, VM)):
            rs = vm * VM
            rows = T.min(VM, mc - rs)
            for vn in T.serial(T.ceildiv(nc, VN)):
                cs = vn * VN
                cols = T.min(VN, nc - cs)
                src = T.alloc.ub((rows, cols), F16)
                T.compute.data_copy_pad(mm1_ws[ms + rs:ms + rs + rows, ns + cs:ns + cs + cols],
                    dst=src, block_count=(1 if CONTIG else rows), block_len=(rows * cols * 2 if CONTIG else cols * 2),
                    src_stride=(I - cols) * 2, dst_stride=0)
                result = T.alloc.ub((rows, cols), F16)
                T.compute.gelu(src, temp, dst=result, data_size=rows * cols)
                T.compute.data_copy_pad(result, dst=act_ws[ms + rs:ms + rs + rows, ns + cs:ns + cs + cols],
                    block_count=(1 if CONTIG else rows), block_len=(rows * cols * 2 if CONTIG else cols * 2), src_stride=0, dst_stride=(I - cols) * 2)
        # The token becomes ready only after all participating producers finish.
        act_ws.push(token=0)

    with T.task("matmul2", grid=(P2,), core_type="AIC") as (core,):
        if P2 == 1:
            act_ws.pop(token=0)
        else:
            act_ws.pop(token=0, consumer=core)
        ms = core // DN2 * SM2
        ns = core % DN2 * SN2
        mc = T.min(SM2, M - ms)
        nc = T.min(SN2, H - ns)
        a_l1 = T.alloc.l1((2 * BM, BK * KA), F16)
        b_l1 = T.alloc.l1((2 * BK * KB, BN), F16)
        acc = T.alloc.l0c((BM, BN), F32)
        a0 = T.alloc.l0a((2 * BM, BK), F16)
        b0 = T.alloc.l0b((2 * BK, BN), F16)
        for mi in T.serial(T.ceildiv(mc, BM)):
            rm = ms + mi * BM
            rows = T.min(BM, ms + mc - rm)
            for ni in T.serial(T.ceildiv(nc, BN)):
                cn = ns + ni * BN
                cols = T.min(BN, ns + nc - cn)
                for ki in T.serial(T.ceildiv(I, BK)):
                    kk = ki * BK
                    ksize = T.min(BK, I - kk)
                    if ki % KA == 0:
                        acount = T.min(BK * KA, I - kk)
                        T.compute.data_copy(act_ws[rm:rm + rows, kk:kk + acount],
                            dst=a_l1[ki // KA % 2 * BM:ki // KA % 2 * BM + rows, 0:acount], overload="nd2nz",
                            nd_num=1, n_value=rows, d_value=acount, src_d_value=I,
                            dst_nz_c0_stride=T.ceildiv(rows, 16) * 16, dst_nz_n_stride=1)
                    if ki % KB == 0:
                        bcount = T.min(BK * KB, I - kk)
                        T.compute.data_copy(W2[kk:kk + bcount, cn:cn + cols],
                            dst=b_l1[ki // KB % 2 * BK * KB:ki // KB % 2 * BK * KB + bcount, 0:cols], overload="nd2nz",
                            nd_num=1, n_value=bcount, d_value=cols, src_d_value=H,
                            dst_nz_c0_stride=T.ceildiv(bcount, 16) * 16, dst_nz_n_stride=1)
                    T.compute.load_data(a_l1[ki // KA % 2 * BM:ki // KA % 2 * BM + rows, ki % KA * BK:ki % KA * BK + ksize],
                        dst=a0[ki % 2 * BM:ki % 2 * BM + rows, 0:ksize],
                        overload="3d_v2", is_set_fmatrix=(ki == 0), fmatrix_mode="LEFT",
                        l1_h=1, l1_w=T.ceildiv(rows, 16) * 16, pad_list=[0, 0, 0, 0],
                        params={"mExtension": T.ceildiv(rows, 16) * 16, "kExtension": T.ceildiv(ksize, 16) * 16,
                                "channelSize": BK * KA, "mStartPt": 0, "kStartPt": ki % KA * BK})
                    T.compute.load_data(b_l1[(ki // KB % 2 * KB + ki % KB) * BK:(ki // KB % 2 * KB + ki % KB) * BK + ksize, 0:cols],
                        dst=b0[ki % 2 * BK:ki % 2 * BK + ksize, 0:cols],
                        overload="3d_v2", is_set_fmatrix=(ki == 0), fmatrix_mode="RIGHT",
                        l1_h=1, l1_w=BK * KB, pad_list=[0, 0, 0, 0],
                        params={"mExtension": T.ceildiv(ksize, 16) * 16, "kExtension": T.ceildiv(cols, 16) * 16,
                                "channelSize": BN, "mStartPt": ki % KB * BK, "kStartPt": 0, "fMatrixCtrl": True})
                    T.compute.gemm(a0[ki % 2 * BM:ki % 2 * BM + rows, 0:ksize], b0[ki % 2 * BK:ki % 2 * BK + ksize, 0:cols], acc[0:rows, 0:cols], init=(ki == 0))
                T.compute.fixpipe(acc[0:rows, 0:cols], dst=Y[rm:rm + rows, cn:cn + cols],
                    format="ROW_MAJOR", m_size=rows, n_size=cols,
                    src_stride=T.ceildiv(rows, 16) * 16, dst_stride=H,
                    quant_pre="F322F16", nd_num=1, src_nd_stride=0, dst_nd_stride=0)
