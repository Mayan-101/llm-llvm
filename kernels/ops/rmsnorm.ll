target triple = "x86_64-pc-linux-gnu"

declare <8 x float> @fast_exp_v8f32(<8 x float> %x)
declare float @fast_exp_s(float) 
declare <8 x float> @llvm.fmuladd.v8f32(<8 x float>, <8 x float>, <8 x float>)
declare float @llvm.fmuladd.f32(float, float, float)
declare float @llvm.vector.reduce.fadd.v8f32(float, <8 x float>)
declare float @llvm.sqrt.f32(float)


; 
; RMSNorm: out[r, j] = (x[r, j] / sqrt(mean(x[r]^2) + eps)) * (w[j] + (add_one ? 1 : 0))
;   Safe when out == x (in-place).
; 
define void @rmsnorm_f32(
    ptr readonly %x,
    ptr noalias readonly %w,
    ptr %out,
    i64 %rows,
    i64 %cols,
    float %eps,
    i32 %add_one) #0 {
entry:
  %r_ok = icmp sgt i64 %rows, 0
  %c_ok = icmp sgt i64 %cols, 0
  %ok   = and i1 %r_ok, %c_ok
  br i1 %ok, label %setup, label %exit

setup:
  %cols8  = and i64 %cols, -8
  %cols_f = sitofp i64 %cols to float
  %add1   = icmp ne i32 %add_one, 0
  %bias_s = select i1 %add1, float 1.0, float 0.0
  %b_ins  = insertelement <8 x float> poison, float %bias_s, i32 0
  %bias_v = shufflevector <8 x float> %b_ins, <8 x float> poison, <8 x i32> zeroinitializer
  br label %r.header

r.header:
  %r     = phi i64 [ 0, %setup ], [ %r.next, %r.latch ]
  %rcond = icmp slt i64 %r, %rows
  br i1 %rcond, label %r.prep, label %exit

r.prep:
  %row_off = mul i64 %r, %cols
  %xr      = getelementptr inbounds float, ptr %x,   i64 %row_off
  %or      = getelementptr inbounds float, ptr %out, i64 %row_off
  br label %ssv.header

; Pass 1: sum of squares
ssv.header:
  %j     = phi i64         [ 0,               %r.prep ], [ %j.next,   %ssv.body ]
  %ss_v  = phi <8 x float> [ zeroinitializer, %r.prep ], [ %ss_v.nxt, %ssv.body ]
  %jcond = icmp slt i64 %j, %cols8
  br i1 %jcond, label %ssv.body, label %ssv.done

ssv.body:
  %xp       = getelementptr inbounds float, ptr %xr, i64 %j
  %xv       = load <8 x float>, ptr %xp, align 4
  %ss_v.nxt = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %xv, <8 x float> %xv, <8 x float> %ss_v)
  %j.next   = add i64 %j, 8
  br label %ssv.header

ssv.done:
  %ss0 = call reassoc float @llvm.vector.reduce.fadd.v8f32(float -0.0, <8 x float> %ss_v)
  br label %sss.header

sss.header:
  %js     = phi i64   [ %j,   %ssv.done ], [ %js.next, %sss.body ]
  %ss_s   = phi float [ %ss0, %ssv.done ], [ %ss_s.n,  %sss.body ]
  %jscond = icmp slt i64 %js, %cols
  br i1 %jscond, label %sss.body, label %norm.calc

sss.body:
  %xps     = getelementptr inbounds float, ptr %xr, i64 %js
  %xvs     = load float, ptr %xps, align 4
  %ss_s.n  = call float @llvm.fmuladd.f32(float %xvs, float %xvs, float %ss_s)
  %js.next = add i64 %js, 1
  br label %sss.header

norm.calc:
  %mean    = fdiv float %ss_s, %cols_f
  %meps    = fadd float %mean, %eps
  %rms     = call float @llvm.sqrt.f32(float %meps)
  %inv_rms = fdiv float 1.0, %rms
  %inv_ins = insertelement <8 x float> poison, float %inv_rms, i32 0
  %inv_v   = shufflevector <8 x float> %inv_ins, <8 x float> poison, <8 x i32> zeroinitializer
  br label %nv.header

; Pass 2: normalize and scale
nv.header:
  %k     = phi i64 [ 0, %norm.calc ], [ %k.next, %nv.body ]
  %kcond = icmp slt i64 %k, %cols8
  br i1 %kcond, label %nv.body, label %ns.header

nv.body:
  %xpk    = getelementptr inbounds float, ptr %xr, i64 %k
  %wpk    = getelementptr inbounds float, ptr %w,  i64 %k
  %opk    = getelementptr inbounds float, ptr %or, i64 %k
  %xvk    = load <8 x float>, ptr %xpk, align 4
  %wvk    = load <8 x float>, ptr %wpk, align 4
  %w_eff  = fadd <8 x float> %wvk, %bias_v
  %x_norm = fmul <8 x float> %xvk, %inv_v
  %y_v    = fmul <8 x float> %x_norm, %w_eff
  store <8 x float> %y_v, ptr %opk, align 4
  %k.next = add i64 %k, 8
  br label %nv.header

ns.header:
  %ks     = phi i64 [ %k, %nv.header ], [ %ks.next, %ns.body ]
  %kscond = icmp slt i64 %ks, %cols
  br i1 %kscond, label %ns.body, label %r.latch

ns.body:
  %xpks    = getelementptr inbounds float, ptr %xr, i64 %ks
  %wpks    = getelementptr inbounds float, ptr %w,  i64 %ks
  %opks    = getelementptr inbounds float, ptr %or, i64 %ks
  %xvks    = load float, ptr %xpks, align 4
  %wvks    = load float, ptr %wpks, align 4
  %ws_eff  = fadd float %wvks, %bias_s
  %xs_norm = fmul float %xvks, %inv_rms
  %ys      = fmul float %xs_norm, %ws_eff
  store float %ys, ptr %opks, align 4
  %ks.next = add i64 %ks, 1
  br label %ns.header

r.latch:
  %r.next = add i64 %r, 1
  br label %r.header

exit:
  ret void
}

; 
; Qwen3_5RMSNormGated: out[r, j] = (x[r, j] * inv_rms) * w[j] * silu(z[r, j])
;   Plain weight w[cols] (no +1 offset). Safe when out == x.
; 
define void @rmsnorm_gated_silu_f32(
    ptr readonly %x,
    ptr noalias readonly %z,
    ptr noalias readonly %w,
    ptr %out,
    i64 %rows,
    i64 %cols,
    float %eps) #0 {
entry:
  %r_ok = icmp sgt i64 %rows, 0
  %c_ok = icmp sgt i64 %cols, 0
  %ok   = and i1 %r_ok, %c_ok
  br i1 %ok, label %setup, label %exit

setup:
  %cols8  = and i64 %cols, -8
  %cols_f = sitofp i64 %cols to float
  %one_i  = insertelement <8 x float> poison, float 1.0, i32 0
  %one_v  = shufflevector <8 x float> %one_i, <8 x float> poison, <8 x i32> zeroinitializer
  br label %r.header

r.header:
  %r     = phi i64 [ 0, %setup ], [ %r.next, %r.latch ]
  %rcond = icmp slt i64 %r, %rows
  br i1 %rcond, label %r.prep, label %exit

r.prep:
  %row_off = mul i64 %r, %cols
  %xr      = getelementptr inbounds float, ptr %x,   i64 %row_off
  %zr      = getelementptr inbounds float, ptr %z,   i64 %row_off
  %or      = getelementptr inbounds float, ptr %out, i64 %row_off
  br label %ssv.header

ssv.header:
  %j     = phi i64         [ 0,               %r.prep ], [ %j.next,   %ssv.body ]
  %ss_v  = phi <8 x float> [ zeroinitializer, %r.prep ], [ %ss_v.nxt, %ssv.body ]
  %jcond = icmp slt i64 %j, %cols8
  br i1 %jcond, label %ssv.body, label %ssv.done

ssv.body:
  %xp       = getelementptr inbounds float, ptr %xr, i64 %j
  %xv       = load <8 x float>, ptr %xp, align 4
  %ss_v.nxt = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %xv, <8 x float> %xv, <8 x float> %ss_v)
  %j.next   = add i64 %j, 8
  br label %ssv.header

ssv.done:
  %ss0 = call reassoc float @llvm.vector.reduce.fadd.v8f32(float -0.0, <8 x float> %ss_v)
  br label %sss.header

sss.header:
  %js     = phi i64   [ %j,   %ssv.done ], [ %js.next, %sss.body ]
  %ss_s   = phi float [ %ss0, %ssv.done ], [ %ss_s.n,  %sss.body ]
  %jscond = icmp slt i64 %js, %cols
  br i1 %jscond, label %sss.body, label %norm.calc

sss.body:
  %xps     = getelementptr inbounds float, ptr %xr, i64 %js
  %xvs     = load float, ptr %xps, align 4
  %ss_s.n  = call float @llvm.fmuladd.f32(float %xvs, float %xvs, float %ss_s)
  %js.next = add i64 %js, 1
  br label %sss.header

norm.calc:
  %mean    = fdiv float %ss_s, %cols_f
  %meps    = fadd float %mean, %eps
  %rms     = call float @llvm.sqrt.f32(float %meps)
  %inv_rms = fdiv float 1.0, %rms
  %inv_ins = insertelement <8 x float> poison, float %inv_rms, i32 0
  %inv_v   = shufflevector <8 x float> %inv_ins, <8 x float> poison, <8 x i32> zeroinitializer
  br label %nv.header

nv.header:
  %k     = phi i64 [ 0, %norm.calc ], [ %k.next, %nv.body ]
  %kcond = icmp slt i64 %k, %cols8
  br i1 %kcond, label %nv.body, label %ns.header

nv.body:
  %xpk    = getelementptr inbounds float, ptr %xr, i64 %k
  %zpk    = getelementptr inbounds float, ptr %zr, i64 %k
  %wpk    = getelementptr inbounds float, ptr %w,  i64 %k
  %opk    = getelementptr inbounds float, ptr %or, i64 %k
  %xvk    = load <8 x float>, ptr %xpk, align 4
  %zvk    = load <8 x float>, ptr %zpk, align 4
  %wvk    = load <8 x float>, ptr %wpk, align 4
  %nz     = fneg <8 x float> %zvk
  %ez     = call <8 x float> @fast_exp_v8f32(<8 x float> %nz)
  %den    = fadd <8 x float> %one_v, %ez
  %silu_z = fdiv <8 x float> %zvk, %den
  %xn     = fmul <8 x float> %xvk, %inv_v
  %xnw    = fmul <8 x float> %xn, %wvk
  %y_v    = fmul <8 x float> %xnw, %silu_z
  store <8 x float> %y_v, ptr %opk, align 4
  %k.next = add i64 %k, 8
  br label %nv.header

ns.header:
  %ks     = phi i64 [ %k, %nv.header ], [ %ks.next, %ns.body ]
  %kscond = icmp slt i64 %ks, %cols
  br i1 %kscond, label %ns.body, label %r.latch

ns.body:
  %xpks    = getelementptr inbounds float, ptr %xr, i64 %ks
  %zpks    = getelementptr inbounds float, ptr %zr, i64 %ks
  %wpks    = getelementptr inbounds float, ptr %w,  i64 %ks
  %opks    = getelementptr inbounds float, ptr %or, i64 %ks
  %xvks    = load float, ptr %xpks, align 4
  %zvks    = load float, ptr %zpks, align 4
  %wvks    = load float, ptr %wpks, align 4
  %nzs     = fneg float %zvks
  %ezs     = call float @fast_exp_s(float %nzs)
  %dens    = fadd float 1.0, %ezs
  %silu_zs = fdiv float %zvks, %dens
  %xns     = fmul float %xvks, %inv_rms
  %xnws    = fmul float %xns, %wvks
  %ys      = fmul float %xnws, %silu_zs
  store float %ys, ptr %opks, align 4
  %ks.next = add i64 %ks, 1
  br label %ns.header

r.latch:
  %r.next = add i64 %r, 1
  br label %r.header

exit:
  ret void
}

; 
; Per-row L2 Normalization with optional scale (e.g. 1/sqrt(dk) for DeltaNet Q)
;   out[r, j] = x[r, j] * (scale / sqrt(sum(x[r]^2) + eps)). Safe in-place.
; 
define void @l2norm_f32(
    ptr readonly %x,
    ptr %out,
    i64 %rows,
    i64 %cols,
    float %eps,
    float %scale) #0 {
entry:
  %r_ok = icmp sgt i64 %rows, 0
  %c_ok = icmp sgt i64 %cols, 0
  %ok   = and i1 %r_ok, %c_ok
  br i1 %ok, label %setup, label %exit

setup:
  %cols8 = and i64 %cols, -8
  br label %r.header

r.header:
  %r     = phi i64 [ 0, %setup ], [ %r.next, %r.latch ]
  %rcond = icmp slt i64 %r, %rows
  br i1 %rcond, label %r.prep, label %exit

r.prep:
  %row_off = mul i64 %r, %cols
  %xr      = getelementptr inbounds float, ptr %x,   i64 %row_off
  %or      = getelementptr inbounds float, ptr %out, i64 %row_off
  br label %ssv.header

ssv.header:
  %j     = phi i64         [ 0,               %r.prep ], [ %j.next,   %ssv.body ]
  %ss_v  = phi <8 x float> [ zeroinitializer, %r.prep ], [ %ss_v.nxt, %ssv.body ]
  %jcond = icmp slt i64 %j, %cols8
  br i1 %jcond, label %ssv.body, label %ssv.done

ssv.body:
  %xp       = getelementptr inbounds float, ptr %xr, i64 %j
  %xv       = load <8 x float>, ptr %xp, align 4
  %ss_v.nxt = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %xv, <8 x float> %xv, <8 x float> %ss_v)
  %j.next   = add i64 %j, 8
  br label %ssv.header

ssv.done:
  %ss0 = call reassoc float @llvm.vector.reduce.fadd.v8f32(float -0.0, <8 x float> %ss_v)
  br label %sss.header

sss.header:
  %js     = phi i64   [ %j,   %ssv.done ], [ %js.next, %sss.body ]
  %ss_s   = phi float [ %ss0, %ssv.done ], [ %ss_s.n,  %sss.body ]
  %jscond = icmp slt i64 %js, %cols
  br i1 %jscond, label %sss.body, label %norm.calc

sss.body:
  %xps     = getelementptr inbounds float, ptr %xr, i64 %js
  %xvs     = load float, ptr %xps, align 4
  %ss_s.n  = call float @llvm.fmuladd.f32(float %xvs, float %xvs, float %ss_s)
  %js.next = add i64 %js, 1
  br label %sss.header

norm.calc:
  %seps   = fadd float %ss_s, %eps
  %nrm    = call float @llvm.sqrt.f32(float %seps)
  %inv_s  = fdiv float %scale, %nrm
  %inv_i  = insertelement <8 x float> poison, float %inv_s, i32 0
  %inv_v  = shufflevector <8 x float> %inv_i, <8 x float> poison, <8 x i32> zeroinitializer
  br label %nv.header

nv.header:
  %k     = phi i64 [ 0, %norm.calc ], [ %k.next, %nv.body ]
  %kcond = icmp slt i64 %k, %cols8
  br i1 %kcond, label %nv.body, label %ns.header

nv.body:
  %xpk    = getelementptr inbounds float, ptr %xr, i64 %k
  %opk    = getelementptr inbounds float, ptr %or, i64 %k
  %xvk    = load <8 x float>, ptr %xpk, align 4
  %y_v    = fmul <8 x float> %xvk, %inv_v
  store <8 x float> %y_v, ptr %opk, align 4
  %k.next = add i64 %k, 8
  br label %nv.header

ns.header:
  %ks     = phi i64 [ %k, %nv.header ], [ %ks.next, %ns.body ]
  %kscond = icmp slt i64 %ks, %cols
  br i1 %kscond, label %ns.body, label %r.latch

ns.body:
  %xpks    = getelementptr inbounds float, ptr %xr, i64 %ks
  %opks    = getelementptr inbounds float, ptr %or, i64 %ks
  %xvks    = load float, ptr %xpks, align 4
  %ys      = fmul float %xvks, %inv_s
  store float %ys, ptr %opks, align 4
  %ks.next = add i64 %ks, 1
  br label %ns.header

r.latch:
  %r.next = add i64 %r, 1
  br label %r.header

exit:
  ret void
}

attributes #0 = { "target-features"="+avx2,+fma" }