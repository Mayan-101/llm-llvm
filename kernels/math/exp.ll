target triple = "x86_64-pc-linux-gnu"

declare <8 x float> @llvm.roundeven.v8f32(<8 x float>)
declare <8 x float> @llvm.minnum.v8f32(<8 x float>, <8 x float>)
declare <8 x float> @llvm.maxnum.v8f32(<8 x float>, <8 x float>)
declare <8 x float> @llvm.fmuladd.v8f32(<8 x float>, <8 x float>, <8 x float>)
declare float @llvm.roundeven.f32(float)
declare float @llvm.minnum.f32(float, float)
declare float @llvm.maxnum.f32(float, float)
declare float @llvm.fmuladd.f32(float, float, float)

define float @fast_exp_s(float %x) #0 {
entry:
  ; Upper bound rounds to 88.37625885 -> n <= 127, biased <= 254 (never +inf)
  ; Lower bound is 1 ULP above -126*ln(2) -> r > 0, never subnormal
  %x_hi = call nnan nsz float @llvm.minnum.f32(float %x,     float 88.3762626647949)
  %x_c  = call nnan nsz float @llvm.maxnum.f32(float %x_hi,  float -87.33654022216796875)

  ; n = roundeven(x_c / ln(2))
  %fx = fmul float %x_c,  0x3FF7154780000000
  %n  = call float @llvm.roundeven.f32(float %fx)

  ; Cody-Waite range reduction (no `reassoc` so ln2_hi + ln2_lo cannot be folded)
  %r1 = call float @llvm.fmuladd.f32(float %n, float -0.693145751953125,float %x_c)
  %r  = call float @llvm.fmuladd.f32(float %n, float -1.428606765330187e-06,float %r1)

  ; Degree-6 Taylor polynomial on [-ln(2)/2, ln(2)/2] (~2 ULP max error, exp(0) == 1.0)
  %p0    = call float @llvm.fmuladd.f32( float %r, float 0x3F56C16C20000000, float 0x3F81111120000000); 1/720, 1/120
  %p1    = call float @llvm.fmuladd.f32(float %r, float %p0, float 0x3FA5555560000000) ; + 1/24
  %p2    = call float @llvm.fmuladd.f32(float %r, float %p1, float 0x3FC5555560000000) ; + 1/6
  %p3    = call float @llvm.fmuladd.f32(float %r, float %p2, float 0.5)                ; + 1/2
  %p4    = call float @llvm.fmuladd.f32(float %r, float %p3, float 1.0)                ; + 1
  %exp_r = call float @llvm.fmuladd.f32(float %r, float %p4, float 1.0)                ; + 1

  ; 2^n via IEEE-754 exponent bits (runs in parallel with polynomial)
  %n_i32     = fptosi float %n to i32
  %biased    = add i32 %n_i32, 127
  %pow2_bits = shl i32 %biased, 23
  %pow2      = bitcast i32 %pow2_bits to float

  %res_raw   = fmul float %exp_r, %pow2

  ; Flush true underflows (x < -87.33654) cleanly to 0.0 instead of FLT_MIN
  %underflow = fcmp olt float %x, -87.33654022216796875
  %res       = select i1 %underflow, float 0.0, float %res_raw
  ret float %res
  
}

define <8 x float> @fast_exp_v8f32(<8 x float> %x) #0 {
entry:
  ; Upper bound rounds to 88.37625885 -> n <= 127, biased <= 254 (never +inf)
  ; Lower bound is 1 ULP above -126*ln(2) -> r > 0, never subnormal
  %x_hi = call nnan nsz <8 x float> @llvm.minnum.v8f32(<8 x float> %x,    <8 x float> splat (float 88.3762626647949))
  %x_c  = call nnan nsz <8 x float> @llvm.maxnum.v8f32(<8 x float> %x_hi, <8 x float> splat (float -87.33654022216796875))

  ; n = roundeven(x_c / ln(2))
  %fx = fmul <8 x float> %x_c, splat (float 0x3FF7154780000000)
  %n  = call <8 x float> @llvm.roundeven.v8f32(<8 x float> %fx)

  ; Cody-Waite range reduction (no `reassoc` so ln2_hi + ln2_lo cannot be folded)
  %r1 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %n, <8 x float> splat (float -0.693145751953125),         <8 x float> %x_c)
  %r  = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %n, <8 x float> splat (float -1.428606765330187e-06),     <8 x float> %r1)

  ; Degree-6 Taylor polynomial on [-ln(2)/2, ln(2)/2] (~2 ULP max error, exp(0) == 1.0)
  %p0    = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %r, <8 x float> splat (float 0x3F56C16C20000000), <8 x float> splat (float 0x3F81111120000000)) ; 1/720, 1/120
  %p1    = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %r, <8 x float> %p0, <8 x float> splat (float 0x3FA5555560000000)) ; + 1/24
  %p2    = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %r, <8 x float> %p1, <8 x float> splat (float 0x3FC5555560000000)) ; + 1/6
  %p3    = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %r, <8 x float> %p2, <8 x float> splat (float 0.5))                ; + 1/2
  %p4    = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %r, <8 x float> %p3, <8 x float> splat (float 1.0))                ; + 1
  %exp_r = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %r, <8 x float> %p4, <8 x float> splat (float 1.0))                ; + 1

  ; 2^n via IEEE-754 exponent bits (runs in parallel with polynomial)
  %n_i32     = fptosi <8 x float> %n to <8 x i32>
  %biased    = add <8 x i32> %n_i32, splat (i32 127)
  %pow2_bits = shl <8 x i32> %biased, splat (i32 23)
  %pow2      = bitcast <8 x i32> %pow2_bits to <8 x float>

  %res_raw   = fmul <8 x float> %exp_r, %pow2

  ; Flush true underflows (x < -87.33654) cleanly to 0.0 instead of FLT_MIN
  %underflow = fcmp olt <8 x float> %x, splat (float -87.33654022216796875)
  %res       = select <8 x i1> %underflow, <8 x float> zeroinitializer, <8 x float> %res_raw
  ret <8 x float> %res
  
}

define float @hmax_v8f32(<8 x float> %v) #0 {
  %hi4 = shufflevector <8 x float> %v, <8 x float> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %lo4 = shufflevector <8 x float> %v, <8 x float> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %c4  = fcmp ogt <4 x float> %hi4, %lo4
  %m4  = select <4 x i1> %c4, <4 x float> %hi4, <4 x float> %lo4
  %hi2 = shufflevector <4 x float> %m4, <4 x float> poison, <2 x i32> <i32 2, i32 3>
  %lo2 = shufflevector <4 x float> %m4, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %c2  = fcmp ogt <2 x float> %hi2, %lo2
  %m2  = select <2 x i1> %c2, <2 x float> %hi2, <2 x float> %lo2
  %e0  = extractelement <2 x float> %m2, i32 0
  %e1  = extractelement <2 x float> %m2, i32 1
  %c1  = fcmp ogt float %e1, %e0
  %res = select i1 %c1, float %e1, float %e0
  ret float %res
}

define float @hsum_v8f32(<8 x float> %v) #0 {
  %hi4 = shufflevector <8 x float> %v, <8 x float> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %lo4 = shufflevector <8 x float> %v, <8 x float> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %s4  = fadd <4 x float> %lo4, %hi4
  %hi2 = shufflevector <4 x float> %s4, <4 x float> poison, <2 x i32> <i32 2, i32 3>
  %lo2 = shufflevector <4 x float> %s4, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %s2  = fadd <2 x float> %lo2, %hi2
  %e0  = extractelement <2 x float> %s2, i32 0
  %e1  = extractelement <2 x float> %s2, i32 1
  %res = fadd float %e0, %e1
  ret float %res
}

define  <8 x float> @clamp_v8f32(<8 x float> %x, float %lo, float %hi) #0 {
  %lo_i = insertelement <8 x float> poison, float %lo, i32 0
  %lo_v = shufflevector <8 x float> %lo_i, <8 x float> poison, <8 x i32> zeroinitializer
  %hi_i = insertelement <8 x float> poison, float %hi, i32 0
  %hi_v = shufflevector <8 x float> %hi_i, <8 x float> poison, <8 x i32> zeroinitializer
  %c_lo = fcmp olt <8 x float> %x, %lo_v
  %t1   = select <8 x i1> %c_lo, <8 x float> %lo_v, <8 x float> %x
  %c_hi = fcmp ogt <8 x float> %t1, %hi_v
  %t2   = select <8 x i1> %c_hi, <8 x float> %hi_v, <8 x float> %t1
  ret <8 x float> %t2
}


define <8 x float> @fast_sigmoid_v8f32(<8 x float> %g) #0 {
  %ng    = fneg <8 x float> %g
  %ng_c  = call <8 x float> @clamp_v8f32(<8 x float> %ng, float -80.0, float 80.0)
  %ex    = call <8 x float> @fast_exp_v8f32(<8 x float> %ng_c)
  %one_i = insertelement <8 x float> poison, float 1.0, i32 0
  %one_v = shufflevector <8 x float> %one_i, <8 x float> poison, <8 x i32> zeroinitializer
  %den   = fadd <8 x float> %one_v, %ex
  %sig   = fdiv <8 x float> %one_v, %den
  ret <8 x float> %sig
}

attributes #0 = { "target-features"="+avx2,+fma" }