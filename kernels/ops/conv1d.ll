target triple = "x86_64-pc-linux-gnu"

declare <8 x float> @fast_exp_v8f32(<8 x float> %x)
declare float @fast_exp_s(float %x)
declare <8 x float> @llvm.fmuladd.v8f32(<8 x float>, <8 x float>, <8 x float>)
declare float @llvm.fmuladd.f32(float, float, float)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly, ptr noalias readonly, i64, i1 immarg)
declare void @llvm.memmove.p0.p0.i64(ptr, ptr readonly, i64, i1 immarg)



; Depthwise Causal Conv1D Decode (single token, fused shift + optional SiLU)
;   x[D]        : current token input
;   w[K, D]     : tap-major weights (w[K-1] = current token, w[0] = oldest)
;   bias[D]     : optional bias (pass null if none)
;   state[K-1,D]: rolling history [t-(K-1) .. t-1], updated in-place
;   out[D]      : output
define void @causal_conv1d_decode(
    ptr noalias readonly %x,
    ptr noalias readonly %w,
    ptr readonly %bias,
    ptr noalias %state,
    ptr noalias writeonly %out,
    i64 %D,
    i64 %K,
    i32 %apply_silu) #0 {
entry:
  %d_ok = icmp sgt i64 %D, 0
  %k_ok = icmp sgt i64 %K, 0
  %ok   = and i1 %d_ok, %k_ok
  br i1 %ok, label %setup, label %exit

setup:
  %D8       = and i64 %D, -8
  %hist     = sub i64 %K, 1
  %has_hist = icmp sgt i64 %hist, 0
  %has_bias = icmp ne ptr %bias, null
  %do_silu  = icmp ne i32 %apply_silu, 0
  %one_i    = insertelement <8 x float> poison, float 1.0, i32 0
  %one_v    = shufflevector <8 x float> %one_i, <8 x float> poison, <8 x i32> zeroinitializer
  %w_last_o = mul i64 %hist, %D
  %w_last   = getelementptr inbounds float, ptr %w, i64 %w_last_o
  %st_last_i = sub i64 %hist, 1
  %st_last_o = mul i64 %st_last_i, %D
  %st_last   = getelementptr float, ptr %state, i64 %st_last_o
  br label %v.header

;  Vector loop over channels d = 0..D8-1 
v.header:
  %d     = phi i64 [ 0, %setup ], [ %d.next, %v.store ]
  %vcond = icmp slt i64 %d, %D8
  br i1 %vcond, label %v.init, label %s.header

v.init:
  br i1 %has_bias, label %v.ld_bias, label %v.taps.prep

v.ld_bias:
  %bp = getelementptr inbounds float, ptr %bias, i64 %d
  %bv = load <8 x float>, ptr %bp, align 4
  br label %v.taps.prep

v.taps.prep:
  %acc_init = phi <8 x float> [ zeroinitializer, %v.init ], [ %bv, %v.ld_bias ]
  %st_d     = getelementptr inbounds float, ptr %state, i64 %d
  %w_d      = getelementptr inbounds float, ptr %w,     i64 %d
  br label %v.k.header

v.k.header:
  %k     = phi i64         [ 0,         %v.taps.prep ], [ %k.next,   %v.k.latch ]
  %stp   = phi ptr         [ %st_d,     %v.taps.prep ], [ %stp.next, %v.k.latch ]
  %wp    = phi ptr         [ %w_d,      %v.taps.prep ], [ %wp.next,  %v.k.latch ]
  %acc   = phi <8 x float> [ %acc_init, %v.taps.prep ], [ %acc.next, %v.k.latch ]
  %kcond = icmp slt i64 %k, %hist
  br i1 %kcond, label %v.k.body, label %v.cur

v.k.body:
  %sv       = load <8 x float>, ptr %stp, align 4
  %wv       = load <8 x float>, ptr %wp,  align 4
  %acc.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %sv, <8 x float> %wv, <8 x float> %acc)
  %k_gt0    = icmp sgt i64 %k, 0
  br i1 %k_gt0, label %v.k.shift, label %v.k.latch

v.k.shift:
  %neg_D    = sub i64 0, %D
  %stp_prev = getelementptr float, ptr %stp, i64 %neg_D
  store <8 x float> %sv, ptr %stp_prev, align 4
  br label %v.k.latch

v.k.latch:
  %stp.next = getelementptr float, ptr %stp, i64 %D
  %wp.next  = getelementptr float, ptr %wp,  i64 %D
  %k.next   = add i64 %k, 1
  br label %v.k.header

v.cur:
  %xp     = getelementptr inbounds float, ptr %x,      i64 %d
  %wlp    = getelementptr inbounds float, ptr %w_last, i64 %d
  %xv     = load <8 x float>, ptr %xp,  align 4
  %wlv    = load <8 x float>, ptr %wlp, align 4
  %acc_f  = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %xv, <8 x float> %wlv, <8 x float> %acc)
  br i1 %has_hist, label %v.push_st, label %v.act

v.push_st:
  %stlp = getelementptr inbounds float, ptr %st_last, i64 %d
  store <8 x float> %xv, ptr %stlp, align 4
  br label %v.act

v.act:
  br i1 %do_silu, label %v.silu, label %v.store

v.silu:
  %na    = fneg <8 x float> %acc_f
  %ea    = call <8 x float> @fast_exp_v8f32(<8 x float> %na)
  %den   = fadd <8 x float> %one_v, %ea
  %siluv = fdiv <8 x float> %acc_f, %den
  br label %v.store

v.store:
  %out_v  = phi <8 x float> [ %acc_f, %v.act ], [ %siluv, %v.silu ]
  %op     = getelementptr inbounds float, ptr %out, i64 %d
  store <8 x float> %out_v, ptr %op, align 4
  %d.next = add i64 %d, 8
  br label %v.header

;  Scalar remainder loop over channels d1 = D8..D-1 
s.header:
  %d1    = phi i64 [ %d, %v.header ], [ %d1.next, %s.store ]
  %scond = icmp slt i64 %d1, %D
  br i1 %scond, label %s.init, label %exit

s.init:
  br i1 %has_bias, label %s.ld_bias, label %s.taps.prep

s.ld_bias:
  %bps = getelementptr inbounds float, ptr %bias, i64 %d1
  %bvs = load float, ptr %bps, align 4
  br label %s.taps.prep

s.taps.prep:
  %accs_init = phi float [ 0.0, %s.init ], [ %bvs, %s.ld_bias ]
  %sts_d     = getelementptr inbounds float, ptr %state, i64 %d1
  %ws_d      = getelementptr inbounds float, ptr %w,     i64 %d1
  br label %s.k.header

s.k.header:
  %ks     = phi i64   [ 0,          %s.taps.prep ], [ %ks.next,   %s.k.latch ]
  %stps   = phi ptr   [ %sts_d,     %s.taps.prep ], [ %stps.next, %s.k.latch ]
  %wps    = phi ptr   [ %ws_d,      %s.taps.prep ], [ %wps.next,  %s.k.latch ]
  %accs   = phi float [ %accs_init, %s.taps.prep ], [ %accs.next, %s.k.latch ]
  %kscond = icmp slt i64 %ks, %hist
  br i1 %kscond, label %s.k.body, label %s.cur

s.k.body:
  %svs       = load float, ptr %stps, align 4
  %wvs       = load float, ptr %wps,  align 4
  %accs.next = call float @llvm.fmuladd.f32(float %svs, float %wvs, float %accs)
  %ks_gt0    = icmp sgt i64 %ks, 0
  br i1 %ks_gt0, label %s.k.shift, label %s.k.latch

s.k.shift:
  %neg_Ds    = sub i64 0, %D
  %stps_prev = getelementptr float, ptr %stps, i64 %neg_Ds
  store float %svs, ptr %stps_prev, align 4
  br label %s.k.latch

s.k.latch:
  %stps.next = getelementptr float, ptr %stps, i64 %D
  %wps.next  = getelementptr float, ptr %wps,  i64 %D
  %ks.next   = add i64 %ks, 1
  br label %s.k.header

s.cur:
  %xps    = getelementptr inbounds float, ptr %x,      i64 %d1
  %wlps   = getelementptr inbounds float, ptr %w_last, i64 %d1
  %xvs    = load float, ptr %xps,  align 4
  %wlvs   = load float, ptr %wlps, align 4
  %accs_f = call float @llvm.fmuladd.f32(float %xvs, float %wlvs, float %accs)
  br i1 %has_hist, label %s.push_st, label %s.act

s.push_st:
  %stlps = getelementptr inbounds float, ptr %st_last, i64 %d1
  store float %xvs, ptr %stlps, align 4
  br label %s.act

s.act:
  br i1 %do_silu, label %s.silu, label %s.store

s.silu:
  %nas    = fneg float %accs_f
  %eas    = call float @fast_exp_s(float %nas)
  %dens   = fadd float 1.0, %eas
  %silus  = fdiv float %accs_f, %dens
  br label %s.store

s.store:
  %out_s   = phi float [ %accs_f, %s.act ], [ %silus, %s.silu ]
  %ops     = getelementptr inbounds float, ptr %out, i64 %d1
  store float %out_s, ptr %ops, align 4
  %d1.next = add i64 %d1, 1
  br label %s.header

exit:
  ret void
}

; 
; Depthwise Causal Conv1D Prefill (N tokens, updates state[K-1, D] in-place)
;   x[N, D], w[K, D], bias[D] (nullable), state[K-1, D], out[N, D]
; 
define void @causal_conv1d_prefill(
    ptr noalias readonly %x,
    ptr noalias readonly %w,
    ptr readonly %bias,
    ptr noalias %state,
    ptr noalias writeonly %out,
    i64 %N,
    i64 %D,
    i64 %K,
    i32 %apply_silu) #0 {
entry:
  %n_ok = icmp sgt i64 %N, 0
  %d_ok = icmp sgt i64 %D, 0
  %k_ok = icmp sgt i64 %K, 0
  %ok1  = and i1 %n_ok, %d_ok
  %ok2  = and i1 %ok1,  %k_ok
  br i1 %ok2, label %setup, label %exit

setup:
  %D8       = and i64 %D, -8
  %hist     = sub i64 %K, 1
  %has_hist = icmp sgt i64 %hist, 0
  %has_bias = icmp ne ptr %bias, null
  %do_silu  = icmp ne i32 %apply_silu, 0
  %one_i    = insertelement <8 x float> poison, float 1.0, i32 0
  %one_v    = shufflevector <8 x float> %one_i, <8 x float> poison, <8 x i32> zeroinitializer
  br label %t.header

t.header:
  %t     = phi i64 [ 0, %setup ], [ %t.next, %t.latch ]
  %tcond = icmp slt i64 %t, %N
  br i1 %tcond, label %t.prep, label %upd_state

t.prep:
  %t_off   = mul i64 %t, %D
  %out_row = getelementptr inbounds float, ptr %out, i64 %t_off
  br label %v.header

; Vector pass across channels d = 0..D8-1
v.header:
  %d     = phi i64 [ 0, %t.prep ], [ %d.next, %v.store ]
  %vcond = icmp slt i64 %d, %D8
  br i1 %vcond, label %v.init, label %s.header

v.init:
  br i1 %has_bias, label %v.ld_bias, label %v.k.header

v.ld_bias:
  %bp = getelementptr inbounds float, ptr %bias, i64 %d
  %bv = load <8 x float>, ptr %bp, align 4
  br label %v.k.header

v.k.header:
  %k     = phi i64         [ 0,               %v.init ], [ 0, %v.ld_bias ], [ %k.next,   %v.k.merge ]
  %acc   = phi <8 x float> [ zeroinitializer, %v.init ], [ %bv, %v.ld_bias ], [ %acc.next, %v.k.merge ]
  %kcond = icmp slt i64 %k, %K
  br i1 %kcond, label %v.k.body, label %v.act

v.k.body:
  %tk     = add i64 %t, %k
  %src_t  = sub i64 %tk, %hist
  %from_s = icmp slt i64 %src_t, 0
  br i1 %from_s, label %v.k.st, label %v.k.x

v.k.st:
  %st_off = mul i64 %tk, %D
  %st_row = getelementptr inbounds float, ptr %state, i64 %st_off
  br label %v.k.merge

v.k.x:
  %x_off = mul i64 %src_t, %D
  %x_row = getelementptr inbounds float, ptr %x, i64 %x_off
  br label %v.k.merge

v.k.merge:
  %srow     = phi ptr [ %st_row, %v.k.st ], [ %x_row, %v.k.x ]
  %sp       = getelementptr inbounds float, ptr %srow, i64 %d
  %w_off    = mul i64 %k, %D
  %w_row    = getelementptr inbounds float, ptr %w, i64 %w_off
  %wp       = getelementptr inbounds float, ptr %w_row, i64 %d
  %xv       = load <8 x float>, ptr %sp, align 4
  %wv       = load <8 x float>, ptr %wp, align 4
  %acc.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %xv, <8 x float> %wv, <8 x float> %acc)
  %k.next   = add i64 %k, 1
  br label %v.k.header

v.act:
  br i1 %do_silu, label %v.silu, label %v.store

v.silu:
  %na    = fneg <8 x float> %acc
  %ea    = call <8 x float> @fast_exp_v8f32(<8 x float> %na)
  %den   = fadd <8 x float> %one_v, %ea
  %siluv = fdiv <8 x float> %acc, %den
  br label %v.store

v.store:
  %out_v  = phi <8 x float> [ %acc, %v.act ], [ %siluv, %v.silu ]
  %op     = getelementptr inbounds float, ptr %out_row, i64 %d
  store <8 x float> %out_v, ptr %op, align 4
  %d.next = add i64 %d, 8
  br label %v.header

; Scalar remainder across channels d1 = D8..D-1
s.header:
  %d1    = phi i64 [ %d, %v.header ], [ %d1.next, %s.store ]
  %scond = icmp slt i64 %d1, %D
  br i1 %scond, label %s.init, label %t.latch

s.init:
  br i1 %has_bias, label %s.ld_bias, label %s.k.header

s.ld_bias:
  %bps = getelementptr inbounds float, ptr %bias, i64 %d1
  %bvs = load float, ptr %bps, align 4
  br label %s.k.header

s.k.header:
  %ks     = phi i64   [ 0,   %s.init ], [ 0, %s.ld_bias ], [ %ks.next,   %s.k.merge ]
  %accs   = phi float [ 0.0, %s.init ], [ %bvs, %s.ld_bias ], [ %accs.next, %s.k.merge ]
  %kscond = icmp slt i64 %ks, %K
  br i1 %kscond, label %s.k.body, label %s.act

s.k.body:
  %tks     = add i64 %t, %ks
  %src_ts  = sub i64 %tks, %hist
  %from_ss = icmp slt i64 %src_ts, 0
  br i1 %from_ss, label %s.k.st, label %s.k.x

s.k.st:
  %st_offs = mul i64 %tks, %D
  %st_rows = getelementptr inbounds float, ptr %state, i64 %st_offs
  br label %s.k.merge

s.k.x:
  %x_offs = mul i64 %src_ts, %D
  %x_rows = getelementptr inbounds float, ptr %x, i64 %x_offs
  br label %s.k.merge

s.k.merge:
  %srows     = phi ptr [ %st_rows, %s.k.st ], [ %x_rows, %s.k.x ]
  %sps       = getelementptr inbounds float, ptr %srows, i64 %d1
  %w_offs    = mul i64 %ks, %D
  %w_rows    = getelementptr inbounds float, ptr %w, i64 %w_offs
  %wps       = getelementptr inbounds float, ptr %w_rows, i64 %d1
  %xvs       = load float, ptr %sps, align 4
  %wvs       = load float, ptr %wps, align 4
  %accs.next = call float @llvm.fmuladd.f32(float %xvs, float %wvs, float %accs)
  %ks.next   = add i64 %ks, 1
  br label %s.k.header

s.act:
  br i1 %do_silu, label %s.silu, label %s.store

s.silu:
  %nas   = fneg float %accs
  %eas   = call float @fast_exp_s(float %nas)
  %dens  = fadd float 1.0, %eas
  %silus = fdiv float %accs, %dens
  br label %s.store

s.store:
  %out_s   = phi float [ %accs, %s.act ], [ %silus, %s.silu ]
  %ops     = getelementptr inbounds float, ptr %out_row, i64 %d1
  store float %out_s, ptr %ops, align 4
  %d1.next = add i64 %d1, 1
  br label %s.header

t.latch:
  %t.next = add i64 %t, 1
  br label %t.header

; Update rolling state[0..hist-1, :] with the last hist tokens
upd_state:
  br i1 %has_hist, label %upd.check, label %exit

upd.check:
  %n_ge_h = icmp sge i64 %N, %hist
  br i1 %n_ge_h, label %upd.full, label %upd.partial

upd.full:
  %src_row0 = sub i64 %N, %hist
  %src_el0  = mul i64 %src_row0, %D
  %src_p    = getelementptr inbounds float, ptr %x, i64 %src_el0
  %cp_el    = mul i64 %hist, %D
  %cp_bytes = shl i64 %cp_el, 2
  call void @llvm.memcpy.p0.p0.i64(ptr %state, ptr %src_p, i64 %cp_bytes, i1 false)
  br label %exit

upd.partial:
  %keep       = sub i64 %hist, %N
  %n_el       = mul i64 %N, %D
  %st_src     = getelementptr inbounds float, ptr %state, i64 %n_el
  %keep_el    = mul i64 %keep, %D
  %keep_bytes = shl i64 %keep_el, 2
  call void @llvm.memmove.p0.p0.i64(ptr %state, ptr %st_src, i64 %keep_bytes, i1 false)
  %st_dst     = getelementptr inbounds float, ptr %state, i64 %keep_el
  %n_bytes    = shl i64 %n_el, 2
  call void @llvm.memcpy.p0.p0.i64(ptr %st_dst, ptr %x, i64 %n_bytes, i1 false)
  br label %exit

exit:
  ret void
}

attributes #0 = { "target-features"="+avx2,+fma" }