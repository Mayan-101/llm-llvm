target triple = "x86_64-pc-linux-gnu"

declare void @gemm_mt(ptr %a, ptr %b, ptr %c, i64 %M, i64 %N, i64 %K, i64 %Nc, i64 %Mc, i64 %Kc, i64 %nthreads)
declare <8 x float> @fast_exp_v8f32(<8 x float> %x)
declare <8 x float> @llvm.fmuladd.v8f32(<8 x float>, <8 x float>, <8 x float>)

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare ptr @aligned_alloc(i64, i64)
declare void @free(ptr)
declare float @fast_exp_s(float %x)
declare <8 x float> @fast_sigmoid_v8f32(<8 x float>)
declare <8 x float> @clamp_v8f32(<8 x float>, float, float )
declare float @hsum_v8f32(<8 x float>)
declare float @hmax_v8f32(<8 x float>)
declare float @hmin_v8f32(<8 x float>)
declare void @transpose_2d(ptr, ptr, i64, i64)
declare void @scale_rows_inplace(ptr, ptr, i64, i64)


define internal void @epilogue_norm_gate(
    ptr noalias readonly %O_acc,
    ptr noalias readonly %l_vec,
    ptr noalias readonly %G,
    ptr noalias writeonly %O,
    i64 %rows,
    i64 %cols) #0 {
entry:
  %cols8    = and i64 %cols, -8
  %has_gate = icmp ne ptr %G, null
  br label %r.header

r.header:
  %r     = phi i64 [ 0, %entry ], [ %r.next, %r.latch ]
  %rcond = icmp slt i64 %r, %rows
  br i1 %rcond, label %r.prep, label %exit

r.prep:
  %lp      = getelementptr inbounds float, ptr %l_vec, i64 %r
  %lv      = load float, ptr %lp, align 4
  %l_pos   = fcmp ogt float %lv, 0.0
  %inv_raw = fdiv float 1.0, %lv
  %inv_l   = select i1 %l_pos, float %inv_raw, float 0.0
  %inv_ins = insertelement <8 x float> poison, float %inv_l, i32 0
  %inv_v   = shufflevector <8 x float> %inv_ins, <8 x float> poison, <8 x i32> zeroinitializer
  %row_off = mul i64 %r, %cols
  %oa_row  = getelementptr inbounds float, ptr %O_acc, i64 %row_off
  %o_row   = getelementptr inbounds float, ptr %O,     i64 %row_off
  br i1 %has_gate, label %gate.prep, label %nogate.v.header

gate.prep:
  %g_row = getelementptr inbounds float, ptr %G, i64 %row_off
  br label %gate.v.header

gate.v.header:
  %gj     = phi i64 [ 0, %gate.prep ], [ %gj.next, %gate.v.body ]
  %gvcond = icmp slt i64 %gj, %cols8
  br i1 %gvcond, label %gate.v.body, label %gate.s.header

gate.v.body:
  %goa_p   = getelementptr inbounds float, ptr %oa_row, i64 %gj
  %gg_p    = getelementptr inbounds float, ptr %g_row,  i64 %gj
  %go_p    = getelementptr inbounds float, ptr %o_row,  i64 %gj
  %goa_v   = load <8 x float>, ptr %goa_p, align 4
  %gg_v    = load <8 x float>, ptr %gg_p,  align 4
  %gsig_v  = call <8 x float> @fast_sigmoid_v8f32(<8 x float> %gg_v)
  %gnorm_v = fmul <8 x float> %goa_v, %inv_v
  %gout_v  = fmul <8 x float> %gnorm_v, %gsig_v
  store <8 x float> %gout_v, ptr %go_p, align 4
  %gj.next = add i64 %gj, 8
  br label %gate.v.header

gate.s.header:
  %gj1    = phi i64 [ %gj, %gate.v.header ], [ %gj1.next, %gate.s.body ]
  %gscond = icmp slt i64 %gj1, %cols
  br i1 %gscond, label %gate.s.body, label %r.latch

gate.s.body:
  %goa_p1   = getelementptr inbounds float, ptr %oa_row, i64 %gj1
  %gg_p1    = getelementptr inbounds float, ptr %g_row,  i64 %gj1
  %go_p1    = getelementptr inbounds float, ptr %o_row,  i64 %gj1
  %goa_s    = load float, ptr %goa_p1, align 4
  %gg_s     = load float, ptr %gg_p1,  align 4
  %gng      = fneg float %gg_s
  %gng_lt   = fcmp olt float %gng, -80.0
  %gng_c1   = select i1 %gng_lt, float -80.0, float %gng
  %gng_gt   = fcmp ogt float %gng_c1, 80.0
  %gng_c2   = select i1 %gng_gt, float 80.0, float %gng_c1
  %gex      = call float @fast_exp_s(float %gng_c2)
  %gden     = fadd float 1.0, %gex
  %gsig_s   = fdiv float 1.0, %gden
  %gnorm_s  = fmul float %goa_s, %inv_l
  %gout_s   = fmul float %gnorm_s, %gsig_s
  store float %gout_s, ptr %go_p1, align 4
  %gj1.next = add i64 %gj1, 1
  br label %gate.s.header

nogate.v.header:
  %nj     = phi i64 [ 0, %r.prep ], [ %nj.next, %nogate.v.body ]
  %nvcond = icmp slt i64 %nj, %cols8
  br i1 %nvcond, label %nogate.v.body, label %nogate.s.header

nogate.v.body:
  %noa_p   = getelementptr inbounds float, ptr %oa_row, i64 %nj
  %no_p    = getelementptr inbounds float, ptr %o_row,  i64 %nj
  %noa_v   = load <8 x float>, ptr %noa_p, align 4
  %nout_v  = fmul <8 x float> %noa_v, %inv_v
  store <8 x float> %nout_v, ptr %no_p, align 4
  %nj.next = add i64 %nj, 8
  br label %nogate.v.header

nogate.s.header:
  %nj1    = phi i64 [ %nj, %nogate.v.header ], [ %nj1.next, %nogate.s.body ]
  %nscond = icmp slt i64 %nj1, %cols
  br i1 %nscond, label %nogate.s.body, label %r.latch

nogate.s.body:
  %noa_p1   = getelementptr inbounds float, ptr %oa_row, i64 %nj1
  %no_p1    = getelementptr inbounds float, ptr %o_row,  i64 %nj1
  %noa_s    = load float, ptr %noa_p1, align 4
  %nout_s   = fmul float %noa_s, %inv_l
  store float %nout_s, ptr %no_p1, align 4
  %nj1.next = add i64 %nj1, 1
  br label %nogate.s.header

r.latch:
  %r.next = add i64 %r, 1
  br label %r.header

exit:
  ret void
}

; ===========================================================================
; Gated FlashAttention-2 Prefill — Single Head
;   Q[Nq, d]    : queries (RMSNorm + partial RoPE already applied)
;   G[Nq, d]    : output gate logits (pass null to skip sigmoid gating)
;   K[Nkv, d]   : keys (full KV cache up to pos_offset + Nq)
;   V[Nkv, d]   : values (full KV cache up to pos_offset + Nq)
;   O[Nq, d]    : gated attention output
;   pos_offset  : global sequence position of Q[0] (0 for fresh prompt)
;   scale       : 1.0 / sqrt(d)  (0.0625 for d = 256)
;   Br, Bc      : runtime Q and KV tile sizes (e.g., Br = 48, Bc = 64)
;   nthreads    : threads passed to @gemm_mt (use 1 when parallelizing across heads)
; ===========================================================================
define void @GatedFlashAttnPrefillHead(
    ptr noalias readonly %Q,
    ptr noalias readonly %G,
    ptr noalias readonly %K,
    ptr noalias readonly %V,
    ptr noalias writeonly %O,
    i64 %Nq,
    i64 %Nkv,
    i64 %d,
    i64 %pos_offset,
    float %scale,
    i64 %Br,
    i64 %Bc,
    i64 %nthreads) #0 {
entry:
  %tail_tmp = alloca [8 x float], align 32
  %nq_ok  = icmp sgt i64 %Nq,  0
  %nkv_ok = icmp sgt i64 %Nkv, 0
  %d_ok   = icmp sgt i64 %d,   0
  %br_ok  = icmp sgt i64 %Br,  0
  %bc_ok  = icmp sgt i64 %Bc,  0
  %ok1    = and i1 %nq_ok, %nkv_ok
  %ok2    = and i1 %ok1,   %d_ok
  %ok3    = and i1 %ok2,   %br_ok
  %ok4    = and i1 %ok3,   %bc_ok
  br i1 %ok4, label %setup, label %exit

setup:
  %has_gate  = icmp ne ptr %G, null
  %scale_ins = insertelement <8 x float> poison, float %scale, i32 0
  %scale_v   = shufflevector <8 x float> %scale_ins, <8 x float> poison, <8 x i32> zeroinitializer

  ; Dynamic blocking params for @gemm_mt (Nc % 16 == 0, Mc % 6 == 0, Kc > 0)
  %br_p5   = add i64 %Br, 5
  %br_d6   = sdiv i64 %br_p5, 6
  %br_r6   = mul i64 %br_d6, 6
  %br_cap  = icmp sgt i64 %br_r6, 288
  %Mc_br   = select i1 %br_cap, i64 288, i64 %br_r6

  %bc_p15  = add i64 %Bc, 15
  %bc_r16  = and i64 %bc_p15, -16
  %bc_cap  = icmp sgt i64 %bc_r16, 256
  %Nc_bc   = select i1 %bc_cap, i64 256, i64 %bc_r16

  %d_p15   = add i64 %d, 15
  %d_r16   = and i64 %d_p15, -16
  %d_ncap  = icmp sgt i64 %d_r16, 256
  %Nc_d    = select i1 %d_ncap, i64 256, i64 %d_r16

  %d_kcap  = icmp sgt i64 %d, 384
  %Kc_d    = select i1 %d_kcap, i64 384, i64 %d

  %bc_kcap = icmp sgt i64 %Bc, 384
  %Kc_bc   = select i1 %bc_kcap, i64 384, i64 %Bc

  ; Single 32-byte aligned scratchpad: m_vec, l_vec, a_vec, S_buf, KT_buf, O_acc
  %br_raw  = shl i64 %Br, 2
  %br_p31  = add i64 %br_raw, 31
  %sz_br   = and i64 %br_p31, -32
  %sz_3br  = mul i64 %sz_br, 3

  %s_el    = mul i64 %Br, %Bc
  %s_raw   = shl i64 %s_el, 2
  %s_p63   = add i64 %s_raw, 63        ; +32 B tail headroom for safe vector loads
  %sz_S    = and i64 %s_p63, -32

  %kt_el   = mul i64 %d, %Bc
  %kt_raw  = shl i64 %kt_el, 2
  %kt_p31  = add i64 %kt_raw, 31
  %sz_KT   = and i64 %kt_p31, -32

  %oa_el   = mul i64 %Br, %d
  %oa_raw  = shl i64 %oa_el, 2
  %oa_p31  = add i64 %oa_raw, 31
  %sz_Oacc = and i64 %oa_p31, -32

  %t1      = add i64 %sz_3br, %sz_S
  %t2      = add i64 %t1,     %sz_KT
  %tot     = add i64 %t2,     %sz_Oacc
  %scratch = call ptr @aligned_alloc(i64 32, i64 %tot)

  %m_vec   = getelementptr i8, ptr %scratch, i64 0
  %l_vec   = getelementptr i8, ptr %m_vec,   i64 %sz_br
  %a_vec   = getelementptr i8, ptr %l_vec,   i64 %sz_br
  %S_buf   = getelementptr i8, ptr %a_vec,   i64 %sz_br
  %KT_buf  = getelementptr i8, ptr %S_buf,   i64 %sz_S
  %O_acc   = getelementptr i8, ptr %KT_buf,  i64 %sz_KT
  br label %q.header

;  Outer loop over Q blocks 
q.header:
  %i0    = phi i64 [ 0, %setup ], [ %i0.next, %q.latch ]
  %qcond = icmp slt i64 %i0, %Nq
  br i1 %qcond, label %q.prep, label %cleanup

q.prep:
  %q_rem   = sub i64 %Nq, %i0
  %q_short = icmp slt i64 %q_rem, %Br
  %br      = select i1 %q_short, i64 %q_rem, i64 %Br

  %i0_d    = mul i64 %i0, %d
  %Q_b     = getelementptr inbounds float, ptr %Q, i64 %i0_d
  %O_b     = getelementptr inbounds float, ptr %O, i64 %i0_d
  %G_off   = getelementptr float, ptr %G, i64 %i0_d
  %G_b     = select i1 %has_gate, ptr %G_off, ptr null

  %br_bytes  = shl i64 %br, 2
  %brd       = mul i64 %br, %d
  %brd_bytes = shl i64 %brd, 2
  call void @llvm.memset.p0.i64(ptr %l_vec, i8 0, i64 %br_bytes,  i1 false)
  call void @llvm.memset.p0.i64(ptr %O_acc, i8 0, i64 %brd_bytes, i1 false)

  ; Causal upper bound: query row (br - 1) can see keys up to pos_offset + i0 + br - 1
  %pos_i0  = add i64 %pos_offset, %i0
  %q_max   = add i64 %pos_i0, %br
  %kv_lt   = icmp slt i64 %q_max, %Nkv
  %kv_end  = select i1 %kv_lt, i64 %q_max, i64 %Nkv
  br label %kv.header

;  Inner loop over KV blocks 
kv.header:
  %j0     = phi i64 [ 0, %q.prep ], [ %j0.next, %kv.latch ]
  %kvcond = icmp slt i64 %j0, %kv_end
  br i1 %kvcond, label %kv.body, label %q.epilogue

kv.body:
  %kv_rem   = sub i64 %kv_end, %j0
  %kv_short = icmp slt i64 %kv_rem, %Bc
  %bc       = select i1 %kv_short, i64 %kv_rem, i64 %Bc

  %j0_d     = mul i64 %j0, %d
  %K_b      = getelementptr inbounds float, ptr %K, i64 %j0_d
  %V_b      = getelementptr inbounds float, ptr %V, i64 %j0_d

  ; S_buf[br, bc] = Q_b[br, d] @ K_b[bc, d]^T
  call void @transpose_2d(ptr %K_b, ptr %KT_buf, i64 %bc, i64 %d)
  %brbc       = mul i64 %br, %bc
  %brbc_bytes = shl i64 %brbc, 2
  call void @llvm.memset.p0.i64(ptr %S_buf, i8 0, i64 %brbc_bytes, i1 false)
  call void @gemm_mt(ptr %Q_b, ptr %KT_buf, ptr %S_buf, i64 %br, i64 %bc, i64 %d, i64 %Nc_bc, i64 %Mc_br, i64 %Kc_d, i64 %nthreads)
  br label %sm.r.header

;  Online softmax & causal masking across rows r = 0..br-1 
sm.r.header:
  %r     = phi i64 [ 0, %kv.body ], [ %r.next, %sm.r.latch ]
  %rcond = icmp slt i64 %r, %br
  br i1 %rcond, label %sm.r.prep, label %kv.pv

sm.r.prep:
  %s_off   = mul i64 %r, %bc
  %s_row   = getelementptr inbounds float, ptr %S_buf, i64 %s_off
  %q_pos   = add i64 %pos_i0, %r
  %lim0    = sub i64 %q_pos, %j0
  %lim     = add i64 %lim0, 1
  %lim_neg = icmp slt i64 %lim, 0
  %lim_c0  = select i1 %lim_neg, i64 0, i64 %lim
  %lim_hi  = icmp sgt i64 %lim_c0, %bc
  %valid   = select i1 %lim_hi, i64 %bc, i64 %lim_c0
  %no_vis  = icmp sle i64 %valid, 0
  br i1 %no_vis, label %sm.zero_all.header, label %sm.max.init

; Completely masked row in this KV block: zero P_row, keep O_acc unchanged (alpha = 1)
sm.zero_all.header:
  %cz_a   = phi i64 [ 0, %sm.r.prep ], [ %cz_a.next, %sm.zero_all.body ]
  %cza_ok = icmp slt i64 %cz_a, %bc
  br i1 %cza_ok, label %sm.zero_all.body, label %sm.zero_all.done

sm.zero_all.body:
  %cz_ap     = getelementptr inbounds float, ptr %s_row, i64 %cz_a
  store float 0.0, ptr %cz_ap, align 4
  %cz_a.next = add i64 %cz_a, 1
  br label %sm.zero_all.header

sm.zero_all.done:
  %av_z = getelementptr inbounds float, ptr %a_vec, i64 %r
  store float 1.0, ptr %av_z, align 4
  br label %sm.r.latch

; Pass A: row max over S_row[0..valid-1]
sm.max.init:
  %valid8   = and i64 %valid, -8
  %s0_val   = load float, ptr %s_row, align 4
  %s0_ins   = insertelement <8 x float> poison, float %s0_val, i32 0
  %m_init_v = shufflevector <8 x float> %s0_ins, <8 x float> poison, <8 x i32> zeroinitializer
  br label %sm.max.v.header

sm.max.v.header:
  %c_mv   = phi i64         [ 0,         %sm.max.init ],   [ %c_mv.next,   %sm.max.v.body ]
  %mv_acc = phi <8 x float> [ %m_init_v, %sm.max.init ],   [ %mv_acc.next, %sm.max.v.body ]
  %mv_ok  = icmp slt i64 %c_mv, %valid8
  br i1 %mv_ok, label %sm.max.v.body, label %sm.max.v.done

sm.max.v.body:
  %mvp         = getelementptr inbounds float, ptr %s_row, i64 %c_mv
  %mv_ld       = load <8 x float>, ptr %mvp, align 4
  %mv_gt       = fcmp ogt <8 x float> %mv_ld, %mv_acc
  %mv_acc.next = select <8 x i1> %mv_gt, <8 x float> %mv_ld, <8 x float> %mv_acc
  %c_mv.next   = add i64 %c_mv, 8
  br label %sm.max.v.header

sm.max.v.done:
  %m_from_v = call float @hmax_v8f32(<8 x float> %mv_acc)
  br label %sm.max.s.header

sm.max.s.header:
  %c_ms  = phi i64   [ %c_mv,    %sm.max.v.done ], [ %c_ms.next, %sm.max.s.body ]
  %m_raw = phi float [ %m_from_v, %sm.max.v.done ], [ %m_raw.next, %sm.max.s.body ]
  %ms_ok = icmp slt i64 %c_ms, %valid
  br i1 %ms_ok, label %sm.max.s.body, label %sm.update

sm.max.s.body:
  %msp        = getelementptr inbounds float, ptr %s_row, i64 %c_ms
  %ms_ld      = load float, ptr %msp, align 4
  %ms_gt      = fcmp ogt float %ms_ld, %m_raw
  %m_raw.next = select i1 %ms_gt, float %ms_ld, float %m_raw
  %c_ms.next  = add i64 %c_ms, 1
  br label %sm.max.s.header

; Pass B: update running max m[r] and rescale factor alpha[r]
sm.update:
  %m_row    = fmul float %m_raw, %scale
  %mp_r     = getelementptr inbounds float, ptr %m_vec, i64 %r
  %lp_r     = getelementptr inbounds float, ptr %l_vec, i64 %r
  %ap_r     = getelementptr inbounds float, ptr %a_vec, i64 %r
  %l_old    = load float, ptr %lp_r, align 4
  %m_old    = load float, ptr %mp_r, align 4
  %is_first = fcmp oeq float %l_old, 0.0
  br i1 %is_first, label %sm.upd.first, label %sm.upd.cont

sm.upd.first:
  br label %sm.upd.merge

sm.upd.cont:
  %mc_gt   = fcmp ogt float %m_row, %m_old
  %m_new_c = select i1 %mc_gt, float %m_row, float %m_old
  %mdiff   = fsub float %m_old, %m_new_c
  %md_lt   = fcmp olt float %mdiff, -80.0
  %md_c1   = select i1 %md_lt, float -80.0, float %mdiff
  %md_gt   = fcmp ogt float %md_c1, 0.0
  %md_c2   = select i1 %md_gt, float 0.0, float %md_c1
  %alpha_c = call float @fast_exp_s(float %md_c2)
  br label %sm.upd.merge

sm.upd.merge:
  %m_new   = phi float [ %m_row,   %sm.upd.first ], [ %m_new_c, %sm.upd.cont ]
  %alpha   = phi float [ 0.0,      %sm.upd.first ], [ %alpha_c, %sm.upd.cont ]
  store float %m_new, ptr %mp_r, align 4
  store float %alpha, ptr %ap_r, align 4
  %neg_m   = fneg float %m_new
  %nm_ins  = insertelement <8 x float> poison, float %neg_m, i32 0
  %neg_m_v = shufflevector <8 x float> %nm_ins, <8 x float> poison, <8 x i32> zeroinitializer
  br label %sm.exp.v.header

; Pass C: P_row[0..valid-1] = exp(S_row * scale - m_new) and row sum l_row
sm.exp.v.header:
  %c_ev   = phi i64         [ 0,               %sm.upd.merge ], [ %c_ev.next,   %sm.exp.v.body ]
  %lv_acc = phi <8 x float> [ zeroinitializer, %sm.upd.merge ], [ %lv_acc.next, %sm.exp.v.body ]
  %ev_ok  = icmp slt i64 %c_ev, %valid8
  br i1 %ev_ok, label %sm.exp.v.body, label %sm.exp.v.done

sm.exp.v.body:
  %evp         = getelementptr inbounds float, ptr %s_row, i64 %c_ev
  %ev_s        = load <8 x float>, ptr %evp, align 4
  %ev_x        = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ev_s, <8 x float> %scale_v, <8 x float> %neg_m_v)
  %ev_xc       = call <8 x float> @clamp_v8f32(<8 x float> %ev_x, float -80.0, float 0.0)
  %ev_p        = call <8 x float> @fast_exp_v8f32(<8 x float> %ev_xc)
  store <8 x float> %ev_p, ptr %evp, align 4
  %lv_acc.next = fadd <8 x float> %lv_acc, %ev_p
  %c_ev.next   = add i64 %c_ev, 8
  br label %sm.exp.v.header

sm.exp.v.done:
  %l_row0  = call float @hsum_v8f32(<8 x float> %lv_acc)
  %rem_e   = sub i64 %valid, %valid8
  %has_rem = icmp sgt i64 %rem_e, 0
  br i1 %has_rem, label %sm.exp.tail.prep, label %sm.exp.done

sm.exp.tail.prep:
  store <8 x float> zeroinitializer, ptr %tail_tmp, align 32
  br label %sm.exp.tail.ld.header

sm.exp.tail.ld.header:
  %tk_l   = phi i64 [ 0, %sm.exp.tail.prep ], [ %tk_l.next, %sm.exp.tail.ld.body ]
  %tkl_ok = icmp slt i64 %tk_l, %rem_e
  br i1 %tkl_ok, label %sm.exp.tail.ld.body, label %sm.exp.tail.vec

sm.exp.tail.ld.body:
  %tidx_l    = add i64 %valid8, %tk_l
  %tsp_l     = getelementptr inbounds float, ptr %s_row, i64 %tidx_l
  %tsv_l     = load float, ptr %tsp_l, align 4
  %tx_mul    = fmul float %tsv_l, %scale
  %tx_sub    = fsub float %tx_mul, %m_new
  %tx_lt     = fcmp olt float %tx_sub, -80.0
  %tx_c1     = select i1 %tx_lt, float -80.0, float %tx_sub
  %tx_gt     = fcmp ogt float %tx_c1, 0.0
  %tx_c2     = select i1 %tx_gt, float 0.0, float %tx_c1
  %ttp_l     = getelementptr inbounds float, ptr %tail_tmp, i64 %tk_l
  store float %tx_c2, ptr %ttp_l, align 4
  %tk_l.next = add i64 %tk_l, 1
  br label %sm.exp.tail.ld.header

sm.exp.tail.vec:
  %tv_in  = load <8 x float>, ptr %tail_tmp, align 32
  %tv_out = call <8 x float> @fast_exp_v8f32(<8 x float> %tv_in)
  store <8 x float> %tv_out, ptr %tail_tmp, align 32
  br label %sm.exp.tail.st.header

sm.exp.tail.st.header:
  %tk_s    = phi i64   [ 0,       %sm.exp.tail.vec ], [ %tk_s.next,    %sm.exp.tail.st.body ]
  %l_row_t = phi float [ %l_row0, %sm.exp.tail.vec ], [ %l_row_t.next, %sm.exp.tail.st.body ]
  %tks_ok  = icmp slt i64 %tk_s, %rem_e
  br i1 %tks_ok, label %sm.exp.tail.st.body, label %sm.exp.done

sm.exp.tail.st.body:
  %ttp_s        = getelementptr inbounds float, ptr %tail_tmp, i64 %tk_s
  %tpv_s        = load float, ptr %ttp_s, align 4
  %tidx_s       = add i64 %valid8, %tk_s
  %tsp_s        = getelementptr inbounds float, ptr %s_row, i64 %tidx_s
  store float %tpv_s, ptr %tsp_s, align 4
  %l_row_t.next = fadd float %l_row_t, %tpv_s
  %tk_s.next    = add i64 %tk_s, 1
  br label %sm.exp.tail.st.header

sm.exp.done:
  %l_row    = phi float [ %l_row0, %sm.exp.v.done ], [ %l_row_t, %sm.exp.tail.st.header ]
  %l_scaled = fmul float %alpha, %l_old
  %l_new    = fadd float %l_scaled, %l_row
  store float %l_new, ptr %lp_r, align 4
  br label %sm.zero_tail.header

; Zero masked columns P_row[valid..bc-1]
sm.zero_tail.header:
  %c_z   = phi i64 [ %valid, %sm.exp.done ], [ %c_z.next, %sm.zero_tail.body ]
  %cz_ok = icmp slt i64 %c_z, %bc
  br i1 %cz_ok, label %sm.zero_tail.body, label %sm.r.latch

sm.zero_tail.body:
  %czp      = getelementptr inbounds float, ptr %s_row, i64 %c_z
  store float 0.0, ptr %czp, align 4
  %c_z.next = add i64 %c_z, 1
  br label %sm.zero_tail.header

sm.r.latch:
  %r.next = add i64 %r, 1
  br label %sm.r.header

; Rescale O_acc rows by alpha[r], then O_acc += P[br, bc] @ V_b[bc, d]
kv.pv:
  %not_first_kv = icmp sgt i64 %j0, 0
  br i1 %not_first_kv, label %kv.rescale, label %kv.gemm

kv.rescale:
  call void @scale_rows_inplace(ptr %O_acc, ptr %a_vec, i64 %br, i64 %d)
  br label %kv.gemm

kv.gemm:
  call void @gemm_mt(ptr %S_buf, ptr %V_b, ptr %O_acc, i64 %br, i64 %d, i64 %bc, i64 %Nc_d, i64 %Mc_br, i64 %Kc_bc, i64 %nthreads)
  br label %kv.latch

kv.latch:
  %j0.next = add i64 %j0, %bc
  br label %kv.header

; Fused O_b = (O_acc / l_vec) * sigmoid(G_b)
q.epilogue:
  call void @epilogue_norm_gate(ptr %O_acc, ptr %l_vec, ptr %G_b, ptr %O_b, i64 %br, i64 %d)
  br label %q.latch

q.latch:
  %i0.next = add i64 %i0, %br
  br label %q.header

cleanup:
  call void @free(ptr %scratch)
  br label %exit

exit:
  ret void
}

; ===========================================================================
; Gated FlashAttention Decode — Single Head (Zero-Heap Tiled Online Softmax)
;   Q[d]          : current token query (RMSNorm + partial RoPE applied)
;   G[d]          : current token output gate logits (pass null to skip gating)
;   K_cache[Nkv,d]: key cache including current token at index Nkv - 1
;   V_cache[Nkv,d]: value cache including current token at index Nkv - 1
;   O[d]          : gated attention output
;   scale         : 1.0 / sqrt(d)  (0.0625 for d = 256)
;   Bc            : runtime KV tile size (e.g., 64 or 128; stack-allocated)
; ===========================================================================
define void @GatedFlashAttnDecodeHead(
    ptr noalias readonly %Q,
    ptr noalias readonly %G,
    ptr noalias readonly %K_cache,
    ptr noalias readonly %V_cache,
    ptr noalias writeonly %O,
    i64 %Nkv,
    i64 %d,
    float %scale,
    i64 %Bc) #0 {
entry:
  %tail_tmp = alloca [8 x float], align 32
  %l_cell   = alloca float, align 4
  %nkv_ok   = icmp sgt i64 %Nkv, 0
  %d_ok     = icmp sgt i64 %d,   0
  %bc_ok    = icmp sgt i64 %Bc,  0
  %ok1      = and i1 %nkv_ok, %d_ok
  %ok2      = and i1 %ok1,    %bc_ok
  br i1 %ok2, label %setup, label %exit

setup:
  %d32    = and i64 %d, -32
  %d8     = and i64 %d, -8
  %Bc_p7  = add i64 %Bc, 7
  %Bc_pad = and i64 %Bc_p7, -8
  %d_p7   = add i64 %d, 7
  %d_pad  = and i64 %d_p7, -8

  %scores = alloca float, i64 %Bc_pad, align 32
  %O_acc  = alloca float, i64 %d_pad,  align 32
  %d_bytes = shl i64 %d, 2
  call void @llvm.memset.p0.i64(ptr %O_acc, i8 0, i64 %d_bytes, i1 false)
  br label %kv.header

kv.header:
  %j0     = phi i64   [ 0,   %setup ],    [ %j0.next, %kv.latch ]
  %m_cur  = phi float [ 0.0, %setup ],    [ %m_new,   %kv.latch ]
  %l_cur  = phi float [ 0.0, %setup ],    [ %l_new,   %kv.latch ]
  %kvcond = icmp slt i64 %j0, %Nkv
  br i1 %kvcond, label %kv.body, label %done

kv.body:
  %kv_rem   = sub i64 %Nkv, %j0
  %kv_short = icmp slt i64 %kv_rem, %Bc
  %bc       = select i1 %kv_short, i64 %kv_rem, i64 %Bc
  %bc4      = and i64 %bc, -4
  %bc8      = and i64 %bc, -8

  %j0_d     = mul i64 %j0, %d
  %K_b      = getelementptr inbounds float, ptr %K_cache, i64 %j0_d
  %V_b      = getelementptr inbounds float, ptr %V_cache, i64 %j0_d
  br label %qk4.header

;  Phase 1: 4-row unrolled Q @ K_b^T * scale 
qk4.header:
  %t4     = phi i64 [ 0, %kv.body ], [ %t4.next, %qk4.store ]
  %t4cond = icmp slt i64 %t4, %bc4
  br i1 %t4cond, label %qk4.prep, label %qk1.header

qk4.prep:
  %t4_d = mul i64 %t4, %d
  %kp0  = getelementptr inbounds float, ptr %K_b, i64 %t4_d
  %kp1  = getelementptr inbounds float, ptr %kp0, i64 %d
  %kp2  = getelementptr inbounds float, ptr %kp1, i64 %d
  %kp3  = getelementptr inbounds float, ptr %kp2, i64 %d
  br label %qk4.kv.header

qk4.kv.header:
  %k4     = phi i64         [ 0,               %qk4.prep ], [ %k4.next,    %qk4.kv.body ]
  %acc0   = phi <8 x float> [ zeroinitializer, %qk4.prep ], [ %acc0.next,  %qk4.kv.body ]
  %acc1   = phi <8 x float> [ zeroinitializer, %qk4.prep ], [ %acc1.next,  %qk4.kv.body ]
  %acc2   = phi <8 x float> [ zeroinitializer, %qk4.prep ], [ %acc2.next,  %qk4.kv.body ]
  %acc3   = phi <8 x float> [ zeroinitializer, %qk4.prep ], [ %acc3.next,  %qk4.kv.body ]
  %k4cond = icmp slt i64 %k4, %d8
  br i1 %k4cond, label %qk4.kv.body, label %qk4.ks.prep

qk4.kv.body:
  %qp4       = getelementptr inbounds float, ptr %Q,   i64 %k4
  %k0p       = getelementptr inbounds float, ptr %kp0, i64 %k4
  %k1p       = getelementptr inbounds float, ptr %kp1, i64 %k4
  %k2p       = getelementptr inbounds float, ptr %kp2, i64 %k4
  %k3p       = getelementptr inbounds float, ptr %kp3, i64 %k4
  %qv4       = load <8 x float>, ptr %qp4, align 4
  %k0v       = load <8 x float>, ptr %k0p, align 4
  %k1v       = load <8 x float>, ptr %k1p, align 4
  %k2v       = load <8 x float>, ptr %k2p, align 4
  %k3v       = load <8 x float>, ptr %k3p, align 4
  %acc0.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %qv4, <8 x float> %k0v, <8 x float> %acc0)
  %acc1.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %qv4, <8 x float> %k1v, <8 x float> %acc1)
  %acc2.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %qv4, <8 x float> %k2v, <8 x float> %acc2)
  %acc3.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %qv4, <8 x float> %k3v, <8 x float> %acc3)
  %k4.next   = add i64 %k4, 8
  br label %qk4.kv.header

qk4.ks.prep:
  %s0_init = call float @hsum_v8f32(<8 x float> %acc0)
  %s1_init = call float @hsum_v8f32(<8 x float> %acc1)
  %s2_init = call float @hsum_v8f32(<8 x float> %acc2)
  %s3_init = call float @hsum_v8f32(<8 x float> %acc3)
  br label %qk4.ks.header

qk4.ks.header:
  %ks4     = phi i64   [ %k4,      %qk4.ks.prep ], [ %ks4.next, %qk4.ks.body ]
  %s0      = phi float [ %s0_init, %qk4.ks.prep ], [ %s0.next,  %qk4.ks.body ]
  %s1      = phi float [ %s1_init, %qk4.ks.prep ], [ %s1.next,  %qk4.ks.body ]
  %s2      = phi float [ %s2_init, %qk4.ks.prep ], [ %s2.next,  %qk4.ks.body ]
  %s3      = phi float [ %s3_init, %qk4.ks.prep ], [ %s3.next,  %qk4.ks.body ]
  %ks4cond = icmp slt i64 %ks4, %d
  br i1 %ks4cond, label %qk4.ks.body, label %qk4.store

qk4.ks.body:
  %qps4     = getelementptr inbounds float, ptr %Q,   i64 %ks4
  %k0ps     = getelementptr inbounds float, ptr %kp0, i64 %ks4
  %k1ps     = getelementptr inbounds float, ptr %kp1, i64 %ks4
  %k2ps     = getelementptr inbounds float, ptr %kp2, i64 %ks4
  %k3ps     = getelementptr inbounds float, ptr %kp3, i64 %ks4
  %qvs4     = load float, ptr %qps4, align 4
  %k0vs     = load float, ptr %k0ps, align 4
  %k1vs     = load float, ptr %k1ps, align 4
  %k2vs     = load float, ptr %k2ps, align 4
  %k3vs     = load float, ptr %k3ps, align 4
  %p0s      = fmul float %qvs4, %k0vs
  %p1s      = fmul float %qvs4, %k1vs
  %p2s      = fmul float %qvs4, %k2vs
  %p3s      = fmul float %qvs4, %k3vs
  %s0.next  = fadd float %s0, %p0s
  %s1.next  = fadd float %s1, %p1s
  %s2.next  = fadd float %s2, %p2s
  %s3.next  = fadd float %s3, %p3s
  %ks4.next = add i64 %ks4, 1
  br label %qk4.ks.header

qk4.store:
  %sc0     = fmul float %s0, %scale
  %sc1     = fmul float %s1, %scale
  %sc2     = fmul float %s2, %scale
  %sc3     = fmul float %s3, %scale
  %sp0     = getelementptr inbounds float, ptr %scores, i64 %t4
  %sp1     = getelementptr inbounds float, ptr %sp0, i64 1
  %sp2     = getelementptr inbounds float, ptr %sp0, i64 2
  %sp3     = getelementptr inbounds float, ptr %sp0, i64 3
  store float %sc0, ptr %sp0, align 4
  store float %sc1, ptr %sp1, align 4
  store float %sc2, ptr %sp2, align 4
  store float %sc3, ptr %sp3, align 4
  %t4.next = add i64 %t4, 4
  br label %qk4.header

; Remainder QK rows (0..3)
qk1.header:
  %t1     = phi i64 [ %t4, %qk4.header ], [ %t1.next, %qk1.store ]
  %t1cond = icmp slt i64 %t1, %bc
  br i1 %t1cond, label %qk1.prep, label %sm.max.init

qk1.prep:
  %t1_d = mul i64 %t1, %d
  %kp_1 = getelementptr inbounds float, ptr %K_b, i64 %t1_d
  br label %qk1.kv.header

qk1.kv.header:
  %k1     = phi i64         [ 0,               %qk1.prep ], [ %k1.next,   %qk1.kv.body ]
  %acc_1  = phi <8 x float> [ zeroinitializer, %qk1.prep ], [ %acc_1.nxt, %qk1.kv.body ]
  %k1cond = icmp slt i64 %k1, %d8
  br i1 %k1cond, label %qk1.kv.body, label %qk1.ks.prep

qk1.kv.body:
  %qp1       = getelementptr inbounds float, ptr %Q,    i64 %k1
  %k1_p      = getelementptr inbounds float, ptr %kp_1, i64 %k1
  %qv1       = load <8 x float>, ptr %qp1,  align 4
  %kv1       = load <8 x float>, ptr %k1_p, align 4
  %acc_1.nxt = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %qv1, <8 x float> %kv1, <8 x float> %acc_1)
  %k1.next   = add i64 %k1, 8
  br label %qk1.kv.header

qk1.ks.prep:
  %s1_0 = call float @hsum_v8f32(<8 x float> %acc_1)
  br label %qk1.ks.header

qk1.ks.header:
  %ks1     = phi i64   [ %k1,  %qk1.ks.prep ], [ %ks1.next, %qk1.ks.body ]
  %sc_acc  = phi float [ %s1_0, %qk1.ks.prep ], [ %sc_acc.n, %qk1.ks.body ]
  %ks1cond = icmp slt i64 %ks1, %d
  br i1 %ks1cond, label %qk1.ks.body, label %qk1.store

qk1.ks.body:
  %qps1     = getelementptr inbounds float, ptr %Q,    i64 %ks1
  %kps1     = getelementptr inbounds float, ptr %kp_1, i64 %ks1
  %qvs1     = load float, ptr %qps1, align 4
  %kvs1     = load float, ptr %kps1, align 4
  %ps1      = fmul float %qvs1, %kvs1
  %sc_acc.n = fadd float %sc_acc, %ps1
  %ks1.next = add i64 %ks1, 1
  br label %qk1.ks.header

qk1.store:
  %sc_fin  = fmul float %sc_acc, %scale
  %sp_1    = getelementptr inbounds float, ptr %scores, i64 %t1
  store float %sc_fin, ptr %sp_1, align 4
  %t1.next = add i64 %t1, 1
  br label %qk1.header

;  Phase 2: Online softmax over scores[0..bc-1] 
sm.max.init:
  %s0_d     = load float, ptr %scores, align 32
  %s0_d_ins = insertelement <8 x float> poison, float %s0_d, i32 0
  %m_init_d = shufflevector <8 x float> %s0_d_ins, <8 x float> poison, <8 x i32> zeroinitializer
  br label %sm.max.v.header

sm.max.v.header:
  %tmv    = phi i64         [ 0,         %sm.max.init ], [ %tmv.next,   %sm.max.v.body ]
  %mv_d   = phi <8 x float> [ %m_init_d, %sm.max.init ], [ %mv_d.next,  %sm.max.v.body ]
  %tmv_ok = icmp slt i64 %tmv, %bc8
  br i1 %tmv_ok, label %sm.max.v.body, label %sm.max.v.done

sm.max.v.body:
  %mvp_d     = getelementptr inbounds float, ptr %scores, i64 %tmv
  %mv_ld_d   = load <8 x float>, ptr %mvp_d, align 32
  %mv_gt_d   = fcmp ogt <8 x float> %mv_ld_d, %mv_d
  %mv_d.next = select <8 x i1> %mv_gt_d, <8 x float> %mv_ld_d, <8 x float> %mv_d
  %tmv.next  = add i64 %tmv, 8
  br label %sm.max.v.header

sm.max.v.done:
  %m_from_vd = call float @hmax_v8f32(<8 x float> %mv_d)
  br label %sm.max.s.header

sm.max.s.header:
  %tms     = phi i64   [ %tmv,       %sm.max.v.done ], [ %tms.next,    %sm.max.s.body ]
  %m_block = phi float [ %m_from_vd, %sm.max.v.done ], [ %m_block.nxt, %sm.max.s.body ]
  %tms_ok  = icmp slt i64 %tms, %bc
  br i1 %tms_ok, label %sm.max.s.body, label %sm.update

sm.max.s.body:
  %msp_d       = getelementptr inbounds float, ptr %scores, i64 %tms
  %ms_ld_d     = load float, ptr %msp_d, align 4
  %ms_gt_d     = fcmp ogt float %ms_ld_d, %m_block
  %m_block.nxt = select i1 %ms_gt_d, float %ms_ld_d, float %m_block
  %tms.next    = add i64 %tms, 1
  br label %sm.max.s.header

sm.update:
  %is_first_d = fcmp oeq float %l_cur, 0.0
  br i1 %is_first_d, label %sm.upd.first, label %sm.upd.cont

sm.upd.first:
  br label %sm.upd.merge

sm.upd.cont:
  %mc_gt_d   = fcmp ogt float %m_block, %m_cur
  %m_new_dc  = select i1 %mc_gt_d, float %m_block, float %m_cur
  %mdiff_d   = fsub float %m_cur, %m_new_dc
  %md_lt_d   = fcmp olt float %mdiff_d, -80.0
  %md_c1_d   = select i1 %md_lt_d, float -80.0, float %mdiff_d
  %md_gt_d   = fcmp ogt float %md_c1_d, 0.0
  %md_c2_d   = select i1 %md_gt_d, float 0.0, float %md_c1_d
  %alpha_dc  = call float @fast_exp_s(float %md_c2_d)
  br label %sm.upd.merge

sm.upd.merge:
  %m_new    = phi float [ %m_block,  %sm.upd.first ], [ %m_new_dc, %sm.upd.cont ]
  %alpha    = phi float [ 0.0,       %sm.upd.first ], [ %alpha_dc, %sm.upd.cont ]
  %mn_ins   = insertelement <8 x float> poison, float %m_new, i32 0
  %m_new_v  = shufflevector <8 x float> %mn_ins, <8 x float> poison, <8 x i32> zeroinitializer
  %al_ins   = insertelement <8 x float> poison, float %alpha, i32 0
  %alpha_v  = shufflevector <8 x float> %al_ins, <8 x float> poison, <8 x i32> zeroinitializer
  br label %sm.exp.v.header

sm.exp.v.header:
  %tev     = phi i64         [ 0,               %sm.upd.merge ], [ %tev.next,    %sm.exp.v.body ]
  %lv_d    = phi <8 x float> [ zeroinitializer, %sm.upd.merge ], [ %lv_d.next,   %sm.exp.v.body ]
  %tev_ok  = icmp slt i64 %tev, %bc8
  br i1 %tev_ok, label %sm.exp.v.body, label %sm.exp.v.done

sm.exp.v.body:
  %evp_d     = getelementptr inbounds float, ptr %scores, i64 %tev
  %ev_sd     = load <8 x float>, ptr %evp_d, align 32
  %ev_xd     = fsub <8 x float> %ev_sd, %m_new_v
  %ev_xcd    = call <8 x float> @clamp_v8f32(<8 x float> %ev_xd, float -80.0, float 0.0)
  %ev_pd     = call <8 x float> @fast_exp_v8f32(<8 x float> %ev_xcd)
  store <8 x float> %ev_pd, ptr %evp_d, align 32
  %lv_d.next = fadd <8 x float> %lv_d, %ev_pd
  %tev.next  = add i64 %tev, 8
  br label %sm.exp.v.header

sm.exp.v.done:
  %l_blk0    = call float @hsum_v8f32(<8 x float> %lv_d)
  %rem_ed    = sub i64 %bc, %bc8
  %has_rem_d = icmp sgt i64 %rem_ed, 0
  br i1 %has_rem_d, label %sm.exp.tail.prep, label %sm.done

sm.exp.tail.prep:
  store <8 x float> zeroinitializer, ptr %tail_tmp, align 32
  br label %sm.exp.tail.ld.header

sm.exp.tail.ld.header:
  %dkl    = phi i64 [ 0, %sm.exp.tail.prep ], [ %dkl.next, %sm.exp.tail.ld.body ]
  %dkl_ok = icmp slt i64 %dkl, %rem_ed
  br i1 %dkl_ok, label %sm.exp.tail.ld.body, label %sm.exp.tail.vec

sm.exp.tail.ld.body:
  %didx_l   = add i64 %bc8, %dkl
  %dsp_l    = getelementptr inbounds float, ptr %scores, i64 %didx_l
  %dsv_l    = load float, ptr %dsp_l, align 4
  %dx_sub   = fsub float %dsv_l, %m_new
  %dx_lt    = fcmp olt float %dx_sub, -80.0
  %dx_c1    = select i1 %dx_lt, float -80.0, float %dx_sub
  %dx_gt    = fcmp ogt float %dx_c1, 0.0
  %dx_c2    = select i1 %dx_gt, float 0.0, float %dx_c1
  %dtp_l    = getelementptr inbounds float, ptr %tail_tmp, i64 %dkl
  store float %dx_c2, ptr %dtp_l, align 4
  %dkl.next = add i64 %dkl, 1
  br label %sm.exp.tail.ld.header

sm.exp.tail.vec:
  %dtv_in  = load <8 x float>, ptr %tail_tmp, align 32
  %dtv_out = call <8 x float> @fast_exp_v8f32(<8 x float> %dtv_in)
  store <8 x float> %dtv_out, ptr %tail_tmp, align 32
  br label %sm.exp.tail.st.header

sm.exp.tail.st.header:
  %dks     = phi i64   [ 0,       %sm.exp.tail.vec ], [ %dks.next,    %sm.exp.tail.st.body ]
  %l_blk_t = phi float [ %l_blk0, %sm.exp.tail.vec ], [ %l_blk_t.nxt, %sm.exp.tail.st.body ]
  %dks_ok  = icmp slt i64 %dks, %rem_ed
  br i1 %dks_ok, label %sm.exp.tail.st.body, label %sm.done

sm.exp.tail.st.body:
  %dtp_s       = getelementptr inbounds float, ptr %tail_tmp, i64 %dks
  %dpv_s       = load float, ptr %dtp_s, align 4
  %didx_s      = add i64 %bc8, %dks
  %dsp_s       = getelementptr inbounds float, ptr %scores, i64 %didx_s
  store float %dpv_s, ptr %dsp_s, align 4
  %l_blk_t.nxt = fadd float %l_blk_t, %dpv_s
  %dks.next    = add i64 %dks, 1
  br label %sm.exp.tail.st.header

sm.done:
  %l_blk  = phi float [ %l_blk0, %sm.exp.v.done ], [ %l_blk_t, %sm.exp.tail.st.header ]
  %l_sc   = fmul float %alpha, %l_cur
  %l_new  = fadd float %l_sc, %l_blk
  br label %pv32.header

;  Phase 3: Strip-tiled O_acc = alpha * O_acc + P_tile @ V_b 
pv32.header:
  %k32     = phi i64 [ 0, %sm.done ], [ %k32.next, %pv32.store ]
  %k32cond = icmp slt i64 %k32, %d32
  br i1 %k32cond, label %pv32.prep, label %pv8.header

pv32.prep:
  %oa32_0   = getelementptr inbounds float, ptr %O_acc, i64 %k32
  %oa32_1   = getelementptr inbounds float, ptr %oa32_0, i64 8
  %oa32_2   = getelementptr inbounds float, ptr %oa32_0, i64 16
  %oa32_3   = getelementptr inbounds float, ptr %oa32_0, i64 24
  %o0_ld    = load <8 x float>, ptr %oa32_0, align 32
  %o1_ld    = load <8 x float>, ptr %oa32_1, align 32
  %o2_ld    = load <8 x float>, ptr %oa32_2, align 32
  %o3_ld    = load <8 x float>, ptr %oa32_3, align 32
  %o0_init  = fmul <8 x float> %o0_ld, %alpha_v
  %o1_init  = fmul <8 x float> %o1_ld, %alpha_v
  %o2_init  = fmul <8 x float> %o2_ld, %alpha_v
  %o3_init  = fmul <8 x float> %o3_ld, %alpha_v
  %vp32_0   = getelementptr inbounds float, ptr %V_b, i64 %k32
  br label %pv32.t.header

pv32.t.header:
  %pt32   = phi i64         [ 0,        %pv32.prep ], [ %pt32.next, %pv32.t.body ]
  %vp32   = phi ptr         [ %vp32_0,  %pv32.prep ], [ %vp32.next, %pv32.t.body ]
  %o0     = phi <8 x float> [ %o0_init, %pv32.prep ], [ %o0.next,   %pv32.t.body ]
  %o1     = phi <8 x float> [ %o1_init, %pv32.prep ], [ %o1.next,   %pv32.t.body ]
  %o2     = phi <8 x float> [ %o2_init, %pv32.prep ], [ %o2.next,   %pv32.t.body ]
  %o3     = phi <8 x float> [ %o3_init, %pv32.prep ], [ %o3.next,   %pv32.t.body ]
  %pt32ok = icmp slt i64 %pt32, %bc
  br i1 %pt32ok, label %pv32.t.body, label %pv32.store

pv32.t.body:
  %pp32      = getelementptr inbounds float, ptr %scores, i64 %pt32
  %ps32      = load float, ptr %pp32, align 4
  %ps32_ins  = insertelement <8 x float> poison, float %ps32, i32 0
  %ps32_v    = shufflevector <8 x float> %ps32_ins, <8 x float> poison, <8 x i32> zeroinitializer
  %vp32_1    = getelementptr inbounds float, ptr %vp32, i64 8
  %vp32_2    = getelementptr inbounds float, ptr %vp32, i64 16
  %vp32_3    = getelementptr inbounds float, ptr %vp32, i64 24
  %v0        = load <8 x float>, ptr %vp32,   align 4
  %v1        = load <8 x float>, ptr %vp32_1, align 4
  %v2        = load <8 x float>, ptr %vp32_2, align 4
  %v3        = load <8 x float>, ptr %vp32_3, align 4
  %o0.next   = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ps32_v, <8 x float> %v0, <8 x float> %o0)
  %o1.next   = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ps32_v, <8 x float> %v1, <8 x float> %o1)
  %o2.next   = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ps32_v, <8 x float> %v2, <8 x float> %o2)
  %o3.next   = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ps32_v, <8 x float> %v3, <8 x float> %o3)
  %vp32.next = getelementptr float, ptr %vp32, i64 %d
  %pt32.next = add i64 %pt32, 1
  br label %pv32.t.header

pv32.store:
  store <8 x float> %o0, ptr %oa32_0, align 32
  store <8 x float> %o1, ptr %oa32_1, align 32
  store <8 x float> %o2, ptr %oa32_2, align 32
  store <8 x float> %o3, ptr %oa32_3, align 32
  %k32.next = add i64 %k32, 32
  br label %pv32.header

; 8-float PV remainder
pv8.header:
  %k8     = phi i64 [ %k32, %pv32.header ], [ %k8.next, %pv8.store ]
  %k8cond = icmp slt i64 %k8, %d8
  br i1 %k8cond, label %pv8.prep, label %pv1.header

pv8.prep:
  %oa8     = getelementptr inbounds float, ptr %O_acc, i64 %k8
  %ob_ld   = load <8 x float>, ptr %oa8, align 32
  %ob_init = fmul <8 x float> %ob_ld, %alpha_v
  %vp8_0   = getelementptr inbounds float, ptr %V_b, i64 %k8
  br label %pv8.t.header

pv8.t.header:
  %pt8   = phi i64         [ 0,        %pv8.prep ], [ %pt8.next, %pv8.t.body ]
  %vp8   = phi ptr         [ %vp8_0,   %pv8.prep ], [ %vp8.next, %pv8.t.body ]
  %ob    = phi <8 x float> [ %ob_init, %pv8.prep ], [ %ob.next,  %pv8.t.body ]
  %pt8ok = icmp slt i64 %pt8, %bc
  br i1 %pt8ok, label %pv8.t.body, label %pv8.store

pv8.t.body:
  %pp8      = getelementptr inbounds float, ptr %scores, i64 %pt8
  %ps8      = load float, ptr %pp8, align 4
  %ps8_ins  = insertelement <8 x float> poison, float %ps8, i32 0
  %ps8_v    = shufflevector <8 x float> %ps8_ins, <8 x float> poison, <8 x i32> zeroinitializer
  %v8       = load <8 x float>, ptr %vp8, align 4
  %ob.next  = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ps8_v, <8 x float> %v8, <8 x float> %ob)
  %vp8.next = getelementptr float, ptr %vp8, i64 %d
  %pt8.next = add i64 %pt8, 1
  br label %pv8.t.header

pv8.store:
  store <8 x float> %ob, ptr %oa8, align 32
  %k8.next = add i64 %k8, 8
  br label %pv8.header

; Scalar PV remainder
pv1.header:
  %ks_p    = phi i64 [ %k8, %pv8.header ], [ %ks_p.next, %pv1.store ]
  %ks_p_ok = icmp slt i64 %ks_p, %d
  br i1 %ks_p_ok, label %pv1.prep, label %kv.latch

pv1.prep:
  %oa1     = getelementptr inbounds float, ptr %O_acc, i64 %ks_p
  %os_ld   = load float, ptr %oa1, align 4
  %os_init = fmul float %os_ld, %alpha
  %vp1_0   = getelementptr inbounds float, ptr %V_b, i64 %ks_p
  br label %pv1.t.header

pv1.t.header:
  %pt1   = phi i64   [ 0,        %pv1.prep ], [ %pt1.next, %pv1.t.body ]
  %vp1   = phi ptr   [ %vp1_0,   %pv1.prep ], [ %vp1.next, %pv1.t.body ]
  %os    = phi float [ %os_init, %pv1.prep ], [ %os.next,  %pv1.t.body ]
  %pt1ok = icmp slt i64 %pt1, %bc
  br i1 %pt1ok, label %pv1.t.body, label %pv1.store

pv1.t.body:
  %pp1      = getelementptr inbounds float, ptr %scores, i64 %pt1
  %ps1_v    = load float, ptr %pp1, align 4
  %v1_s     = load float, ptr %vp1, align 4
  %pv1_prod = fmul float %ps1_v, %v1_s
  %os.next  = fadd float %os, %pv1_prod
  %vp1.next = getelementptr float, ptr %vp1, i64 %d
  %pt1.next = add i64 %pt1, 1
  br label %pv1.t.header

pv1.store:
  store float %os, ptr %oa1, align 4
  %ks_p.next = add i64 %ks_p, 1
  br label %pv1.header

kv.latch:
  %j0.next = add i64 %j0, %bc
  br label %kv.header

;  Phase 4: Fused O = (O_acc / l_cur) * sigmoid(G) 
done:
  store float %l_cur, ptr %l_cell, align 4
  call void @epilogue_norm_gate(ptr %O_acc, ptr %l_cell, ptr %G, ptr %O, i64 1, i64 %d)
  br label %exit

exit:
  ret void
}

attributes #0 = { "target-features"="+avx2,+fma" }