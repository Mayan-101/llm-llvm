target triple = "x86_64-pc-linux-gnu"

declare <8 x float> @fast_exp_v8f32(<8 x float> %x)
declare float @fast_exp_s(float %x) 

; out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
define void @swiglu_f32(ptr readonly %gate, ptr readonly %up, ptr %out, i64 %n) #0 {
entry:
  %ok = icmp sgt i64 %n, 0
  br i1 %ok, label %setup, label %exit

setup:
  %n8    = and i64 %n, -8
  %one_i = insertelement <8 x float> poison, float 1.0, i32 0
  %one_v = shufflevector <8 x float> %one_i, <8 x float> poison, <8 x i32> zeroinitializer
  br label %v.header

v.header:
  %i     = phi i64 [ 0, %setup ], [ %i.next, %v.body ]
  %vcond = icmp slt i64 %i, %n8
  br i1 %vcond, label %v.body, label %s.header

v.body:
  %gp     = getelementptr inbounds float, ptr %gate, i64 %i
  %up_p   = getelementptr inbounds float, ptr %up,   i64 %i
  %op     = getelementptr inbounds float, ptr %out,  i64 %i
  %gv     = load <8 x float>, ptr %gp,   align 4
  %uv     = load <8 x float>, ptr %up_p, align 4
  %ng     = fneg <8 x float> %gv
  %eg     = call <8 x float> @fast_exp_v8f32(<8 x float> %ng)
  %den    = fadd <8 x float> %one_v, %eg
  %silu   = fdiv <8 x float> %gv, %den
  %res    = fmul <8 x float> %silu, %uv
  store <8 x float> %res, ptr %op, align 4
  %i.next = add i64 %i, 8
  br label %v.header

s.header:
  %i1    = phi i64 [ %i, %v.header ], [ %i1.next, %s.body ]
  %scond = icmp slt i64 %i1, %n
  br i1 %scond, label %s.body, label %exit

s.body:
  %gp1     = getelementptr inbounds float, ptr %gate, i64 %i1
  %up1     = getelementptr inbounds float, ptr %up,   i64 %i1
  %op1     = getelementptr inbounds float, ptr %out,  i64 %i1
  %gs      = load float, ptr %gp1, align 4
  %us      = load float, ptr %up1, align 4
  %ngs     = fneg float %gs
  %egs     = call float @fast_exp_s(float %ngs)
  %dens    = fadd float 1.0, %egs
  %silus   = fdiv float %gs, %dens
  %ress    = fmul float %silus, %us
  store float %ress, ptr %op1, align 4
  %i1.next = add i64 %i1, 1
  br label %s.header

exit:
  ret void
}

; Residual add: dst[i] += src[i]
define void @vec_add_inplace_f32(ptr noalias %dst, ptr noalias readonly %src, i64 %n) #0 {
entry:
  %ok = icmp sgt i64 %n, 0
  br i1 %ok, label %setup, label %exit

setup:
  %n8 = and i64 %n, -8
  br label %v.header

v.header:
  %i     = phi i64 [ 0, %setup ], [ %i.next, %v.body ]
  %vcond = icmp slt i64 %i, %n8
  br i1 %vcond, label %v.body, label %s.header

v.body:
  %dp     = getelementptr inbounds float, ptr %dst, i64 %i
  %sp     = getelementptr inbounds float, ptr %src, i64 %i
  %dv     = load <8 x float>, ptr %dp, align 4
  %sv     = load <8 x float>, ptr %sp, align 4
  %sum    = fadd <8 x float> %dv, %sv
  store <8 x float> %sum, ptr %dp, align 4
  %i.next = add i64 %i, 8
  br label %v.header

s.header:
  %i1    = phi i64 [ %i, %v.header ], [ %i1.next, %s.body ]
  %scond = icmp slt i64 %i1, %n
  br i1 %scond, label %s.body, label %exit

s.body:
  %dp1     = getelementptr inbounds float, ptr %dst, i64 %i1
  %sp1     = getelementptr inbounds float, ptr %src, i64 %i1
  %ds      = load float, ptr %dp1, align 4
  %ss      = load float, ptr %sp1, align 4
  %sums    = fadd float %ds, %ss
  store float %sums, ptr %dp1, align 4
  %i1.next = add i64 %i1, 1
  br label %s.header

exit:
  ret void
}

attributes #0 = { "target-features"="+avx2,+fma" }