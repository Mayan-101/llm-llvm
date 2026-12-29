target triple = "x86_64-pc-linux-gnu"

declare void @gemm_mt(ptr %a, ptr %b, ptr %c, i64 %M, i64 %N, i64 %K, i64 %Nc, i64 %Mc, i64 %Kc, i64 %nthreads)
declare <8 x float> @fast_exp_v8f32(<8 x float> %x)
declare <8 x float> @llvm.fmuladd.v8f32(<8 x float>, <8 x float>, <8 x float>)

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare ptr @aligned_alloc(i64, i64)
declare void @free(ptr)


; Helper: transpose src[rows, cols] -> dst[cols, rows]

define internal void @transpose_2d(ptr noalias readonly %src, ptr noalias writeonly %dst, i64 %rows, i64 %cols) #0 {
entry:
  br label %r.header

r.header:
  %r     = phi i64 [ 0, %entry ], [ %r.next, %r.latch ]
  %rcond = icmp slt i64 %r, %rows
  br i1 %rcond, label %r.prep, label %exit

r.prep:
  %src_off = mul i64 %r, %cols
  %src_row = getelementptr inbounds float, ptr %src, i64 %src_off
  %dst_col = getelementptr inbounds float, ptr %dst, i64 %r
  br label %c.header

c.header:
  %c     = phi i64 [ 0, %r.prep ],        [ %c.next, %c.body ]
  %dp    = phi ptr [ %dst_col, %r.prep ], [ %dp.next, %c.body ]
  %ccond = icmp slt i64 %c, %cols
  br i1 %ccond, label %c.body, label %r.latch

c.body:
  %sp      = getelementptr inbounds float, ptr %src_row, i64 %c
  %v       = load float, ptr %sp, align 4
  store float %v, ptr %dp, align 4
  %dp.next = getelementptr float, ptr %dp, i64 %rows
  %c.next  = add i64 %c, 1
  br label %c.header

r.latch:
  %r.next = add i64 %r, 1
  br label %r.header

exit:
  ret void
}


; Helper: dst[r, :] = scales[r] * src[r, :]

define internal void @scale_rows(ptr noalias readonly %src, ptr noalias readonly %scales, ptr noalias writeonly %dst, i64 %rows, i64 %cols) #0 {
entry:
  %cols8 = and i64 %cols, -8
  br label %r.header

r.header:
  %r     = phi i64 [ 0, %entry ], [ %r.next, %r.latch ]
  %rcond = icmp slt i64 %r, %rows
  br i1 %rcond, label %r.prep, label %exit

r.prep:
  %sc_p    = getelementptr inbounds float, ptr %scales, i64 %r
  %sc      = load float, ptr %sc_p, align 4
  %sc_ins  = insertelement <8 x float> poison, float %sc, i32 0
  %sc_vec  = shufflevector <8 x float> %sc_ins, <8 x float> poison, <8 x i32> zeroinitializer
  %row_off = mul i64 %r, %cols
  %src_row = getelementptr inbounds float, ptr %src, i64 %row_off
  %dst_row = getelementptr inbounds float, ptr %dst, i64 %row_off
  br label %v.header

v.header:
  %j     = phi i64 [ 0, %r.prep ], [ %j.next, %v.body ]
  %vcond = icmp slt i64 %j, %cols8
  br i1 %vcond, label %v.body, label %s.header

v.body:
  %sp     = getelementptr inbounds float, ptr %src_row, i64 %j
  %dp     = getelementptr inbounds float, ptr %dst_row, i64 %j
  %v      = load <8 x float>, ptr %sp, align 4
  %res    = fmul <8 x float> %v, %sc_vec
  store <8 x float> %res, ptr %dp, align 4
  %j.next = add i64 %j, 8
  br label %v.header

s.header:
  %j1    = phi i64 [ %j, %v.header ], [ %j1.next, %s.body ]
  %scond = icmp slt i64 %j1, %cols
  br i1 %scond, label %s.body, label %r.latch

s.body:
  %sp1     = getelementptr inbounds float, ptr %src_row, i64 %j1
  %dp1     = getelementptr inbounds float, ptr %dst_row, i64 %j1
  %v1      = load float, ptr %sp1, align 4
  %res1    = fmul float %v1, %sc
  store float %res1, ptr %dp1, align 4
  %j1.next = add i64 %j1, 1
  br label %s.header

r.latch:
  %r.next = add i64 %r, 1
  br label %r.header

exit:
  ret void
}


; Helper: mat[r, j] *= scales[j] in-place

define internal void @scale_cols_inplace(ptr noalias %mat, ptr noalias readonly %scales, i64 %rows, i64 %cols) #0 {
entry:
  %cols8 = and i64 %cols, -8
  br label %r.header

r.header:
  %r     = phi i64 [ 0, %entry ], [ %r.next, %r.latch ]
  %rcond = icmp slt i64 %r, %rows
  br i1 %rcond, label %r.prep, label %exit

r.prep:
  %row_off = mul i64 %r, %cols
  %row_p   = getelementptr inbounds float, ptr %mat, i64 %row_off
  br label %v.header

v.header:
  %j     = phi i64 [ 0, %r.prep ], [ %j.next, %v.body ]
  %vcond = icmp slt i64 %j, %cols8
  br i1 %vcond, label %v.body, label %s.header

v.body:
  %mp     = getelementptr inbounds float, ptr %row_p, i64 %j
  %sp     = getelementptr inbounds float, ptr %scales, i64 %j
  %mv     = load <8 x float>, ptr %mp, align 4
  %sv     = load <8 x float>, ptr %sp, align 4
  %res    = fmul <8 x float> %mv, %sv
  store <8 x float> %res, ptr %mp, align 4
  %j.next = add i64 %j, 8
  br label %v.header

s.header:
  %j1    = phi i64 [ %j, %v.header ], [ %j1.next, %s.body ]
  %scond = icmp slt i64 %j1, %cols
  br i1 %scond, label %s.body, label %r.latch

s.body:
  %mp1     = getelementptr inbounds float, ptr %row_p, i64 %j1
  %sp1     = getelementptr inbounds float, ptr %scales, i64 %j1
  %mv1     = load float, ptr %mp1, align 4
  %sv1     = load float, ptr %sp1, align 4
  %res1    = fmul float %mv1, %sv1
  store float %res1, ptr %mp1, align 4
  %j1.next = add i64 %j1, 1
  br label %s.header

r.latch:
  %r.next = add i64 %r, 1
  br label %r.header

exit:
  ret void
}


; Helper: buf[0..len-1] *= scalar s in-place

define internal void @scale_buf_inplace(ptr noalias %buf, float %s, i64 %len) #0 {
entry:
  %len8  = and i64 %len, -8
  %s_ins = insertelement <8 x float> poison, float %s, i32 0
  %s_vec = shufflevector <8 x float> %s_ins, <8 x float> poison, <8 x i32> zeroinitializer
  br label %v.header

v.header:
  %i     = phi i64 [ 0, %entry ], [ %i.next, %v.body ]
  %vcond = icmp slt i64 %i, %len8
  br i1 %vcond, label %v.body, label %s.header

v.body:
  %p      = getelementptr inbounds float, ptr %buf, i64 %i
  %v      = load <8 x float>, ptr %p, align 4
  %res    = fmul <8 x float> %v, %s_vec
  store <8 x float> %res, ptr %p, align 4
  %i.next = add i64 %i, 8
  br label %v.header

s.header:
  %i1    = phi i64 [ %i, %v.header ], [ %i1.next, %s.body ]
  %scond = icmp slt i64 %i1, %len
  br i1 %scond, label %s.body, label %exit

s.body:
  %p1      = getelementptr inbounds float, ptr %buf, i64 %i1
  %v1      = load float, ptr %p1, align 4
  %res1    = fmul float %v1, %s
  store float %res1, ptr %p1, align 4
  %i1.next = add i64 %i1, 1
  br label %s.header

exit:
  ret void
}


; Helper: In-place unit lower-triangular solve (I + L) X = X_rhs
;   L is [c, c] (strictly lower triangular, row stride c)
;   X is [c, cols] (row stride cols), overwritten in-place
;   Tiled by 32 floats along cols (4 YMM accumulators live across j = 0..t-1)

define internal void @trsv_unit_lower_inplace(ptr noalias readonly %L, ptr noalias %X, i64 %c, i64 %cols) #0 {
entry:
  %cols32 = and i64 %cols, -32
  %cols8  = and i64 %cols, -8
  br label %t.header

t.header:
  %t     = phi i64 [ 1, %entry ], [ %t.next, %t.latch ]
  %tcond = icmp slt i64 %t, %c
  br i1 %tcond, label %t.prep, label %exit

t.prep:
  %l_off = mul i64 %t, %c
  %l_row = getelementptr inbounds float, ptr %L, i64 %l_off
  %x_off = mul i64 %t, %cols
  %x_t   = getelementptr inbounds float, ptr %X, i64 %x_off
  br label %d32.header

; --- 32-float strip loop ---
d32.header:
  %d32     = phi i64 [ 0, %t.prep ], [ %d32.next, %d32.store ]
  %d32cond = icmp slt i64 %d32, %cols32
  br i1 %d32cond, label %d32.body, label %d8.header

d32.body:
  %xt0      = getelementptr inbounds float, ptr %x_t, i64 %d32
  %xt1      = getelementptr inbounds float, ptr %xt0, i64 8
  %xt2      = getelementptr inbounds float, ptr %xt0, i64 16
  %xt3      = getelementptr inbounds float, ptr %xt0, i64 24
  %a0_init  = load <8 x float>, ptr %xt0, align 4
  %a1_init  = load <8 x float>, ptr %xt1, align 4
  %a2_init  = load <8 x float>, ptr %xt2, align 4
  %a3_init  = load <8 x float>, ptr %xt3, align 4
  %xj32_0   = getelementptr inbounds float, ptr %X, i64 %d32
  br label %j32.header

j32.header:
  %j32     = phi i64         [ 0,        %d32.body ], [ %j32.next,  %j32.body ]
  %xj32    = phi ptr         [ %xj32_0,  %d32.body ], [ %xj32.next, %j32.body ]
  %a0      = phi <8 x float> [ %a0_init, %d32.body ], [ %a0.next,   %j32.body ]
  %a1      = phi <8 x float> [ %a1_init, %d32.body ], [ %a1.next,   %j32.body ]
  %a2      = phi <8 x float> [ %a2_init, %d32.body ], [ %a2.next,   %j32.body ]
  %a3      = phi <8 x float> [ %a3_init, %d32.body ], [ %a3.next,   %j32.body ]
  %j32cond = icmp slt i64 %j32, %t
  br i1 %j32cond, label %j32.body, label %d32.store

j32.body:
  %lp32      = getelementptr inbounds float, ptr %l_row, i64 %j32
  %lv32      = load float, ptr %lp32, align 4
  %nl32      = fneg float %lv32
  %nl32_ins  = insertelement <8 x float> poison, float %nl32, i32 0
  %nl32_vec  = shufflevector <8 x float> %nl32_ins, <8 x float> poison, <8 x i32> zeroinitializer
  %xj32_1    = getelementptr inbounds float, ptr %xj32, i64 8
  %xj32_2    = getelementptr inbounds float, ptr %xj32, i64 16
  %xj32_3    = getelementptr inbounds float, ptr %xj32, i64 24
  %x0        = load <8 x float>, ptr %xj32,   align 4
  %x1        = load <8 x float>, ptr %xj32_1, align 4
  %x2        = load <8 x float>, ptr %xj32_2, align 4
  %x3        = load <8 x float>, ptr %xj32_3, align 4
  %a0.next   = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %nl32_vec, <8 x float> %x0, <8 x float> %a0)
  %a1.next   = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %nl32_vec, <8 x float> %x1, <8 x float> %a1)
  %a2.next   = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %nl32_vec, <8 x float> %x2, <8 x float> %a2)
  %a3.next   = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %nl32_vec, <8 x float> %x3, <8 x float> %a3)
  %xj32.next = getelementptr float, ptr %xj32, i64 %cols
  %j32.next  = add i64 %j32, 1
  br label %j32.header

d32.store:
  store <8 x float> %a0, ptr %xt0, align 4
  store <8 x float> %a1, ptr %xt1, align 4
  store <8 x float> %a2, ptr %xt2, align 4
  store <8 x float> %a3, ptr %xt3, align 4
  %d32.next = add i64 %d32, 32
  br label %d32.header

; --- 8-float remainder loop ---
d8.header:
  %d8     = phi i64 [ %d32, %d32.header ], [ %d8.next, %d8.store ]
  %d8cond = icmp slt i64 %d8, %cols8
  br i1 %d8cond, label %d8.body, label %d1.header

d8.body:
  %xt8     = getelementptr inbounds float, ptr %x_t, i64 %d8
  %b0_init = load <8 x float>, ptr %xt8, align 4
  %xj8_0   = getelementptr inbounds float, ptr %X, i64 %d8
  br label %j8.header

j8.header:
  %j8     = phi i64         [ 0,        %d8.body ], [ %j8.next,  %j8.body ]
  %xj8    = phi ptr         [ %xj8_0,   %d8.body ], [ %xj8.next, %j8.body ]
  %b0     = phi <8 x float> [ %b0_init, %d8.body ], [ %b0.next,  %j8.body ]
  %j8cond = icmp slt i64 %j8, %t
  br i1 %j8cond, label %j8.body, label %d8.store

j8.body:
  %lp8      = getelementptr inbounds float, ptr %l_row, i64 %j8
  %lv8      = load float, ptr %lp8, align 4
  %nl8      = fneg float %lv8
  %nl8_ins  = insertelement <8 x float> poison, float %nl8, i32 0
  %nl8_vec  = shufflevector <8 x float> %nl8_ins, <8 x float> poison, <8 x i32> zeroinitializer
  %xv8      = load <8 x float>, ptr %xj8, align 4
  %b0.next  = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %nl8_vec, <8 x float> %xv8, <8 x float> %b0)
  %xj8.next = getelementptr float, ptr %xj8, i64 %cols
  %j8.next  = add i64 %j8, 1
  br label %j8.header

d8.store:
  store <8 x float> %b0, ptr %xt8, align 4
  %d8.next = add i64 %d8, 8
  br label %d8.header

; --- Scalar remainder loop ---
d1.header:
  %d1     = phi i64 [ %d8, %d8.header ], [ %d1.next, %d1.store ]
  %d1cond = icmp slt i64 %d1, %cols
  br i1 %d1cond, label %d1.body, label %t.latch

d1.body:
  %xt1s    = getelementptr inbounds float, ptr %x_t, i64 %d1
  %s0_init = load float, ptr %xt1s, align 4
  %xj1_0   = getelementptr inbounds float, ptr %X, i64 %d1
  br label %j1.header

j1.header:
  %j1     = phi i64   [ 0,        %d1.body ], [ %j1.next,  %j1.body ]
  %xj1    = phi ptr   [ %xj1_0,   %d1.body ], [ %xj1.next, %j1.body ]
  %s0     = phi float [ %s0_init, %d1.body ], [ %s0.next,  %j1.body ]
  %j1cond = icmp slt i64 %j1, %t
  br i1 %j1cond, label %j1.body, label %d1.store

j1.body:
  %lp1      = getelementptr inbounds float, ptr %l_row, i64 %j1
  %lv1      = load float, ptr %lp1, align 4
  %xv1      = load float, ptr %xj1, align 4
  %prod1    = fmul float %lv1, %xv1
  %s0.next  = fsub float %s0, %prod1
  %xj1.next = getelementptr float, ptr %xj1, i64 %cols
  %j1.next  = add i64 %j1, 1
  br label %j1.header

d1.store:
  store float %s0, ptr %xt1s, align 4
  %d1.next = add i64 %d1, 1
  br label %d1.header

t.latch:
  %t.next = add i64 %t, 1
  br label %t.header

exit:
  ret void
}

; Chunkwise Flash Linear Attention (Gated DeltaNet) Prefill — Single Head
;   S[dk, dv]  : incoming state, updated in-place
;   Q[N, dk]   : queries  (already Conv1D'd, L2-norm'd, and scaled by 1/sqrt(dk) if used)
;   K[N, dk]   : keys     (already Conv1D'd and L2-norm'd)
;   V[N, dv]   : values
;   g[N]       : per-token log-decay (<= 0.0)
;   beta[N]    : per-token write rate
;   O[N, dv]   : outputs
;   N, dk, dv  : sequence length, key dim, value dim (all > 0)
;   C          : runtime chunk size (> 0; multiples of 48 align cleanly with 6x16 & AVX2)
;   nthreads   : threads passed to @gemm_mt (use 1 when parallelizing across heads)

define void @DeltaNetPrefillHead(
    ptr noalias %S,
    ptr noalias readonly %Q,
    ptr noalias readonly %K,
    ptr noalias readonly %V,
    ptr noalias readonly %g,
    ptr noalias readonly %beta,
    ptr noalias writeonly %O,
    i64 %N,
    i64 %dk,
    i64 %dv,
    i64 %C,
    i64 %nthreads) #0 {
entry:
  %n_ok  = icmp sgt i64 %N, 0
  %dk_ok = icmp sgt i64 %dk, 0
  %dv_ok = icmp sgt i64 %dv, 0
  %c_ok  = icmp sgt i64 %C, 0
  %ok1   = and i1 %n_ok, %dk_ok
  %ok2   = and i1 %ok1, %dv_ok
  %ok3   = and i1 %ok2, %c_ok
  br i1 %ok3, label %setup, label %exit

setup:
  ; Dynamic blocking params satisfying @gemm's constraints (Nc % 16 == 0, Mc % 6 == 0, Kc > 0)
  %dv_p15   = add i64 %dv, 15
  %dv_r16   = and i64 %dv_p15, -16
  %dv_cap   = icmp sgt i64 %dv_r16, 256
  %Nc_dv    = select i1 %dv_cap, i64 256, i64 %dv_r16

  %c_p15    = add i64 %C, 15
  %c_r16    = and i64 %c_p15, -16
  %c_nc_cap = icmp sgt i64 %c_r16, 256
  %Nc_c     = select i1 %c_nc_cap, i64 256, i64 %c_r16

  %c_p5     = add i64 %C, 5
  %c_d6     = sdiv i64 %c_p5, 6
  %c_r6     = mul i64 %c_d6, 6
  %c_mc_cap = icmp sgt i64 %c_r6, 288
  %Mc_c     = select i1 %c_mc_cap, i64 288, i64 %c_r6

  %dk_p5     = add i64 %dk, 5
  %dk_d6     = sdiv i64 %dk_p5, 6
  %dk_r6     = mul i64 %dk_d6, 6
  %dk_mc_cap = icmp sgt i64 %dk_r6, 288
  %Mc_dk     = select i1 %dk_mc_cap, i64 288, i64 %dk_r6

  %c_kc_cap  = icmp sgt i64 %C, 384
  %Kc_c      = select i1 %c_kc_cap, i64 384, i64 %C

  %dk_kc_cap = icmp sgt i64 %dk, 384
  %Kc_dk     = select i1 %dk_kc_cap, i64 384, i64 %dk

  %s_elems = mul i64 %dk, %dv

  ; Round C up to a multiple of 8 floats (32 bytes) for aligned AVX2 vector accesses
  %C_p7   = add i64 %C, 7
  %C_pad  = and i64 %C_p7, -8
  %sz_vec = shl i64 %C_pad, 2          ; bytes for [C_pad] floats (mult of 32)
  %sz_4v  = shl i64 %sz_vec, 2         ; G, gamma, gamma_end, scale_w

  %m_el   = mul i64 %C, %C_pad
  %sz_m   = shl i64 %m_el, 2           ; M_mask[C, C_pad] (mult of 32)

  %b_el   = mul i64 %C, %C
  %b_raw  = shl i64 %b_el, 2
  %b_p31  = add i64 %b_raw, 31
  %sz_b   = and i64 %b_p31, -32        ; B_buf[C, C]

  %kt_el  = mul i64 %dk, %C
  %kt_raw = shl i64 %kt_el, 2
  %kt_p31 = add i64 %kt_raw, 31
  %sz_kt  = and i64 %kt_p31, -32       ; KT_buf[dk, C] and WQ_buf[C, dk]

  %u_el   = mul i64 %C, %dv
  %u_raw  = shl i64 %u_el, 2
  %u_p31  = add i64 %u_raw, 31
  %sz_u   = and i64 %u_p31, -32        ; U_buf[C, dv]

  ; Single 32-byte-aligned scratchpad allocation
  %t1      = add i64 %sz_4v, %sz_m
  %t2      = add i64 %t1,    %sz_b
  %t3      = add i64 %t2,    %sz_kt
  %t4      = add i64 %t3,    %sz_u
  %tot     = add i64 %t4,    %sz_kt
  %scratch = call ptr @aligned_alloc(i64 32, i64 %tot)

  %G         = getelementptr i8, ptr %scratch,   i64 0
  %gamma     = getelementptr i8, ptr %G,         i64 %sz_vec
  %gamma_end = getelementptr i8, ptr %gamma,     i64 %sz_vec
  %scale_w   = getelementptr i8, ptr %gamma_end, i64 %sz_vec
  %M_mask    = getelementptr i8, ptr %scale_w,   i64 %sz_vec
  %B_buf     = getelementptr i8, ptr %M_mask,    i64 %sz_m
  %KT_buf    = getelementptr i8, ptr %B_buf,     i64 %sz_b
  %U_buf     = getelementptr i8, ptr %KT_buf,    i64 %sz_kt
  %WQ_buf    = getelementptr i8, ptr %U_buf,     i64 %sz_u
  br label %chunk.header

chunk.header:
  %s     = phi i64 [ 0, %setup ], [ %s.next, %chunk.latch ]
  %scond = icmp slt i64 %s, %N
  br i1 %scond, label %chunk.body, label %cleanup

chunk.body:
  %rem      = sub i64 %N, %s
  %is_short = icmp slt i64 %rem, %C
  %c        = select i1 %is_short, i64 %rem, i64 %C

  %s_dk = mul i64 %s, %dk
  %s_dv = mul i64 %s, %dv
  %Q_b  = getelementptr inbounds float, ptr %Q,    i64 %s_dk
  %K_b  = getelementptr inbounds float, ptr %K,    i64 %s_dk
  %V_b  = getelementptr inbounds float, ptr %V,    i64 %s_dv
  %O_b  = getelementptr inbounds float, ptr %O,    i64 %s_dv
  %g_b  = getelementptr inbounds float, ptr %g,    i64 %s
  %b_b  = getelementptr inbounds float, ptr %beta, i64 %s
  br label %s1.cumsum.header


; Stage 1: Cumsum G, vectorized gamma / gamma_end, and causal mask M_mask

s1.cumsum.header:
  %ct    = phi i64   [ 0,   %chunk.body ],     [ %ct.next,    %s1.cumsum.body ]
  %g_acc = phi float [ 0.0, %chunk.body ],     [ %g_acc.next, %s1.cumsum.body ]
  %ct_ok = icmp slt i64 %ct, %c
  br i1 %ct_ok, label %s1.cumsum.body, label %s1.pad.header

s1.cumsum.body:
  %gb_p       = getelementptr inbounds float, ptr %g_b, i64 %ct
  %gt_val     = load float, ptr %gb_p, align 4
  %g_acc.next = fadd float %g_acc, %gt_val
  %G_p        = getelementptr inbounds float, ptr %G, i64 %ct
  store float %g_acc.next, ptr %G_p, align 4
  %ct.next    = add i64 %ct, 1
  br label %s1.cumsum.header

; Pad G[c..C_pad-1] with G[c-1] so vectorized exp never sees positive differences
s1.pad.header:
  %tp    = phi i64 [ %c, %s1.cumsum.header ], [ %tp.next, %s1.pad.body ]
  %tp_ok = icmp slt i64 %tp, %C_pad
  br i1 %tp_ok, label %s1.pad.body, label %s1.exp.prep

s1.pad.body:
  %G_pad   = getelementptr inbounds float, ptr %G, i64 %tp
  store float %g_acc, ptr %G_pad, align 4
  %tp.next = add i64 %tp, 1
  br label %s1.pad.header

s1.exp.prep:
  %gl_ins = insertelement <8 x float> poison, float %g_acc, i32 0
  %gl_vec = shufflevector <8 x float> %gl_ins, <8 x float> poison, <8 x i32> zeroinitializer
  br label %s1.exp.header

s1.exp.header:
  %iv    = phi i64 [ 0, %s1.exp.prep ], [ %iv.next, %s1.exp.body ]
  %iv_ok = icmp slt i64 %iv, %C_pad
  br i1 %iv_ok, label %s1.exp.body, label %s1w.header

s1.exp.body:
  %gv_p    = getelementptr inbounds float, ptr %G, i64 %iv
  %gv      = load <8 x float>, ptr %gv_p, align 32
  %gam_v   = call <8 x float> @fast_exp_v8f32(<8 x float> %gv)
  %gam_p   = getelementptr inbounds float, ptr %gamma, i64 %iv
  store <8 x float> %gam_v, ptr %gam_p, align 32
  %diff_e  = fsub <8 x float> %gl_vec, %gv
  %game_v  = call <8 x float> @fast_exp_v8f32(<8 x float> %diff_e)
  %game_p  = getelementptr inbounds float, ptr %gamma_end, i64 %iv
  store <8 x float> %game_v, ptr %game_p, align 32
  %iv.next = add i64 %iv, 8
  br label %s1.exp.header

; Precompute scale_w[t] = -beta[t] * gamma[t] so Stage 3 solves (-W) directly
s1w.header:
  %wt    = phi i64 [ 0, %s1.exp.header ], [ %wt.next, %s1w.body ]
  %wt_ok = icmp slt i64 %wt, %c
  br i1 %wt_ok, label %s1w.body, label %s1m.t.header

s1w.body:
  %wb_p    = getelementptr inbounds float, ptr %b_b,     i64 %wt
  %wg_p    = getelementptr inbounds float, ptr %gamma,   i64 %wt
  %ws_p    = getelementptr inbounds float, ptr %scale_w, i64 %wt
  %wb_v    = load float, ptr %wb_p, align 4
  %wg_v    = load float, ptr %wg_p, align 4
  %wbg     = fmul float %wb_v, %wg_v
  %wnbg    = fneg float %wbg
  store float %wnbg, ptr %ws_p, align 4
  %wt.next = add i64 %wt, 1
  br label %s1w.header

; Build lower-triangular causal decay mask M_mask[mt, 0..mt] (row stride C_pad)
s1m.t.header:
  %mt    = phi i64 [ 0, %s1w.header ], [ %mt.next, %s1m.t.latch ]
  %mt_ok = icmp slt i64 %mt, %c
  br i1 %mt_ok, label %s1m.t.body, label %s2.gemm

s1m.t.body:
  %mtg_p    = getelementptr inbounds float, ptr %G, i64 %mt
  %mtg_s    = load float, ptr %mtg_p, align 4
  %mtg_ins  = insertelement <8 x float> poison, float %mtg_s, i32 0
  %mtg_vec  = shufflevector <8 x float> %mtg_ins, <8 x float> poison, <8 x i32> zeroinitializer
  %mt32     = trunc i64 %mt to i32
  %mt32_ins = insertelement <8 x i32> poison, i32 %mt32, i32 0
  %mt32_vec = shufflevector <8 x i32> %mt32_ins, <8 x i32> poison, <8 x i32> zeroinitializer
  %mrow_off = mul i64 %mt, %C_pad
  %m_row    = getelementptr inbounds float, ptr %M_mask, i64 %mrow_off
  br label %s1m.j.header

s1m.j.header:
  %mj    = phi i64 [ 0, %s1m.t.body ], [ %mj.next, %s1m.j.body ]
  %mj_ok = icmp sle i64 %mj, %mt
  br i1 %mj_ok, label %s1m.j.body, label %s1m.t.latch

s1m.j.body:
  %mj32       = trunc i64 %mj to i32
  %mj32_ins   = insertelement <8 x i32> poison, i32 %mj32, i32 0
  %mj32_vec   = shufflevector <8 x i32> %mj32_ins, <8 x i32> poison, <8 x i32> zeroinitializer
  %j_idx      = add <8 x i32> %mj32_vec, <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %le_mask    = icmp sle <8 x i32> %j_idx, %mt32_vec
  %gj_p       = getelementptr inbounds float, ptr %G, i64 %mj
  %gj_v       = load <8 x float>, ptr %gj_p, align 32
  %mdiff      = fsub <8 x float> %mtg_vec, %gj_v
  %safe_mdiff = select <8 x i1> %le_mask, <8 x float> %mdiff, <8 x float> zeroinitializer
  %mexp       = call <8 x float> @fast_exp_v8f32(<8 x float> %safe_mdiff)
  %mval       = select <8 x i1> %le_mask, <8 x float> %mexp, <8 x float> zeroinitializer
  %mp         = getelementptr inbounds float, ptr %m_row, i64 %mj
  store <8 x float> %mval, ptr %mp, align 32
  %mj.next    = add i64 %mj, 8
  br label %s1m.j.header

s1m.t.latch:
  %mt.next = add i64 %mt, 1
  br label %s1m.t.header


; Stage 2: KT_buf = K_b^T, B_buf = K_b @ KT_buf, then mask to strictly lower L

s2.gemm:
  call void @transpose_2d(ptr %K_b, ptr %KT_buf, i64 %c, i64 %dk)
  %cc       = mul i64 %c, %c
  %cc_bytes = shl i64 %cc, 2
  call void @llvm.memset.p0.i64(ptr %B_buf, i8 0, i64 %cc_bytes, i1 false)
  call void @gemm_mt(ptr %K_b, ptr %KT_buf, ptr %B_buf, i64 %c, i64 %c, i64 %dk, i64 %Nc_c, i64 %Mc_c, i64 %Kc_dk, i64 %nthreads)
  br label %s2.t.header

s2.t.header:
  %s2_t  = phi i64 [ 0, %s2.gemm ], [ %s2_t.next, %s2.t.latch ]
  %s2_ok = icmp slt i64 %s2_t, %c
  br i1 %s2_ok, label %s2.t.body, label %s3.solve

s2.t.body:
  %s2_bp  = getelementptr inbounds float, ptr %b_b, i64 %s2_t
  %s2_bt  = load float, ptr %s2_bp, align 4
  %s2_bo  = mul i64 %s2_t, %c
  %s2_br  = getelementptr inbounds float, ptr %B_buf,  i64 %s2_bo
  %s2_mo  = mul i64 %s2_t, %C_pad
  %s2_mr  = getelementptr inbounds float, ptr %M_mask, i64 %s2_mo
  br label %s2.j.header

s2.j.header:
  %s2_j   = phi i64 [ 0, %s2.t.body ], [ %s2_j.next, %s2.j.body ]
  %s2_jok = icmp slt i64 %s2_j, %s2_t
  br i1 %s2_jok, label %s2.j.body, label %s2.z.header

s2.j.body:
  %s2_bjp    = getelementptr inbounds float, ptr %s2_br, i64 %s2_j
  %s2_mjp    = getelementptr inbounds float, ptr %s2_mr, i64 %s2_j
  %s2_bv     = load float, ptr %s2_bjp, align 4
  %s2_mv     = load float, ptr %s2_mjp, align 4
  %s2_bm     = fmul float %s2_bt, %s2_mv
  %s2_lv     = fmul float %s2_bm, %s2_bv
  store float %s2_lv, ptr %s2_bjp, align 4
  %s2_j.next = add i64 %s2_j, 1
  br label %s2.j.header

s2.z.header:
  %s2_z   = phi i64 [ %s2_t, %s2.j.header ], [ %s2_z.next, %s2.z.body ]
  %s2_zok = icmp slt i64 %s2_z, %c
  br i1 %s2_zok, label %s2.z.body, label %s2.t.latch

s2.z.body:
  %s2_zp     = getelementptr inbounds float, ptr %s2_br, i64 %s2_z
  store float 0.0, ptr %s2_zp, align 4
  %s2_z.next = add i64 %s2_z, 1
  br label %s2.z.header

s2.t.latch:
  %s2_t.next = add i64 %s2_t, 1
  br label %s2.t.header


; Stage 3 & 4: Solve U and (-W), then Delta = U + (-W) @ S in-place in U_buf

s3.solve:
  call void @scale_rows(ptr %V_b, ptr %b_b,     ptr %U_buf,  i64 %c, i64 %dv)
  call void @scale_rows(ptr %K_b, ptr %scale_w, ptr %WQ_buf, i64 %c, i64 %dk)
  call void @trsv_unit_lower_inplace(ptr %B_buf, ptr %U_buf,  i64 %c, i64 %dv)
  call void @trsv_unit_lower_inplace(ptr %B_buf, ptr %WQ_buf, i64 %c, i64 %dk)

  ; Stage 4: U_buf += (-W) @ S  ==>  U_buf now holds Delta = U - W @ S
  call void @gemm_mt(ptr %WQ_buf, ptr %S, ptr %U_buf, i64 %c, i64 %dv, i64 %dk, i64 %Nc_dv, i64 %Mc_c, i64 %Kc_dk, i64 %nthreads)


; Stage 5a: Inter-chunk output O_b = (D_gamma Q_b) @ S (reuses WQ_buf)

  call void @scale_rows(ptr %Q_b, ptr %gamma, ptr %WQ_buf, i64 %c, i64 %dk)
  %cdv       = mul i64 %c, %dv
  %cdv_bytes = shl i64 %cdv, 2
  call void @llvm.memset.p0.i64(ptr %O_b, i8 0, i64 %cdv_bytes, i1 false)
  call void @gemm_mt(ptr %WQ_buf, ptr %S, ptr %O_b, i64 %c, i64 %dv, i64 %dk, i64 %Nc_dv, i64 %Mc_c, i64 %Kc_dk, i64 %nthreads)


; Stage 5b: Intra-chunk output O_b += ((Q_b @ KT_buf) * M_mask) @ Delta

  call void @llvm.memset.p0.i64(ptr %B_buf, i8 0, i64 %cc_bytes, i1 false)
  call void @gemm_mt(ptr %Q_b, ptr %KT_buf, ptr %B_buf, i64 %c, i64 %c, i64 %dk, i64 %Nc_c, i64 %Mc_c, i64 %Kc_dk, i64 %nthreads)
  br label %s5.t.header

s5.t.header:
  %s5_t  = phi i64 [ 0, %s3.solve ], [ %s5_t.next, %s5.t.latch ]
  %s5_ok = icmp slt i64 %s5_t, %c
  br i1 %s5_ok, label %s5.t.body, label %s5.out

s5.t.body:
  %s5_bo = mul i64 %s5_t, %c
  %s5_br = getelementptr inbounds float, ptr %B_buf,  i64 %s5_bo
  %s5_mo = mul i64 %s5_t, %C_pad
  %s5_mr = getelementptr inbounds float, ptr %M_mask, i64 %s5_mo
  br label %s5.j.header

s5.j.header:
  %s5_j   = phi i64 [ 0, %s5.t.body ], [ %s5_j.next, %s5.j.body ]
  %s5_jok = icmp sle i64 %s5_j, %s5_t
  br i1 %s5_jok, label %s5.j.body, label %s5.z.prep

s5.j.body:
  %s5_bjp    = getelementptr inbounds float, ptr %s5_br, i64 %s5_j
  %s5_mjp    = getelementptr inbounds float, ptr %s5_mr, i64 %s5_j
  %s5_bv     = load float, ptr %s5_bjp, align 4
  %s5_mv     = load float, ptr %s5_mjp, align 4
  %s5_prod   = fmul float %s5_bv, %s5_mv
  store float %s5_prod, ptr %s5_bjp, align 4
  %s5_j.next = add i64 %s5_j, 1
  br label %s5.j.header

s5.z.prep:
  %s5_z0 = add i64 %s5_t, 1
  br label %s5.z.header

s5.z.header:
  %s5_z   = phi i64 [ %s5_z0, %s5.z.prep ], [ %s5_z.next, %s5.z.body ]
  %s5_zok = icmp slt i64 %s5_z, %c
  br i1 %s5_zok, label %s5.z.body, label %s5.t.latch

s5.z.body:
  %s5_zp     = getelementptr inbounds float, ptr %s5_br, i64 %s5_z
  store float 0.0, ptr %s5_zp, align 4
  %s5_z.next = add i64 %s5_z, 1
  br label %s5.z.header

s5.t.latch:
  %s5_t.next = add i64 %s5_t, 1
  br label %s5.t.header

s5.out:
  call void @gemm_mt(ptr %B_buf, ptr %U_buf, ptr %O_b, i64 %c, i64 %dv, i64 %c, i64 %Nc_dv, i64 %Mc_c, i64 %Kc_c, i64 %nthreads)


; Stage 6: Advance state S = gamma[c-1] * S + K_tilde^T @ Delta

  call void @scale_cols_inplace(ptr %KT_buf, ptr %gamma_end, i64 %dk, i64 %c)
  %c_m1       = sub i64 %c, 1
  %gl_p       = getelementptr inbounds float, ptr %gamma, i64 %c_m1
  %gamma_last = load float, ptr %gl_p, align 4
  call void @scale_buf_inplace(ptr %S, float %gamma_last, i64 %s_elems)
  call void @gemm_mt(ptr %KT_buf, ptr %U_buf, ptr %S, i64 %dk, i64 %dv, i64 %c, i64 %Nc_dv, i64 %Mc_dk, i64 %Kc_c, i64 %nthreads)
  br label %chunk.latch

chunk.latch:
  %s.next = add i64 %s, %c
  br label %chunk.header

cleanup:
  call void @free(ptr %scratch)
  br label %exit

exit:
  ret void
}

attributes #0 = { "target-features"="+avx2,+fma" }