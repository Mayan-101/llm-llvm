target triple = "x86_64-pc-linux-gnu"

declare <8 x float> @llvm.roundeven.v8f32(<8 x float>)
declare <8 x float> @llvm.minnum.v8f32(<8 x float>, <8 x float>)
declare <8 x float> @llvm.maxnum.v8f32(<8 x float>, <8 x float>)
declare <8 x float> @llvm.fmuladd.v8f32(<8 x float>, <8 x float>, <8 x float>)
declare float @llvm.roundeven.f32(float)
declare float @llvm.minnum.f32(float, float)
declare float @llvm.maxnum.f32(float, float)
declare float @llvm.fmuladd.f32(float, float, float)

define float @fast_log_f32(float %x) #0 {
  %bits       = bitcast float %x to i32
  %exp_raw    = lshr i32 %bits, 23
  %exp_masked = and i32 %exp_raw, 255
  %e_i32      = sub nsw i32 %exp_masked, 127
  %e          = sitofp i32 %e_i32 to float

  ; Normalize mantissa m into [1.0, 2.0)
  %mant_bits  = and i32 %bits, 8388607        ; 0x007FFFFF
  %m_bits     = or i32 %mant_bits, 1065353216 ; 0x3F800000 (1.0f)
  %m          = bitcast i32 %m_bits to float

  ; Reduce to u = (m - 1) / (m + 1) in [0, 1/3], ln(m) = 2 * u * (1 + u^2/3 + u^4/5 + u^6/7 + u^8/9)
  %num        = fsub float %m, 1.0
  %den        = fadd float %m, 1.0
  %u          = fdiv float %num, %den
  %u2         = fmul float %u, %u

  %p0         = call float @llvm.fmuladd.f32(float %u2, float 0x3FBC71C720000000, float 0x3FC24924A0000000) ; 1/9, 1/7
  %p1         = call float @llvm.fmuladd.f32(float %u2, float %p0, float 0x3FC99999A0000000)                  ; + 1/5
  %p2         = call float @llvm.fmuladd.f32(float %u2, float %p1, float 0x3FD5555560000000)                  ; + 1/3
  %p3         = call float @llvm.fmuladd.f32(float %u2, float %p2, float 1.0)                                 ; + 1
  %u2x        = fmul float %u, 2.0
  %ln_m       = fmul float %u2x, %p3

  ; ln(x) = e * ln(2) + ln(m)
  %res        = call float @llvm.fmuladd.f32(float %e, float 0x3FE62E4300000000, float %ln_m)
  ret float %res
}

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

define float @clamp_f32(float %x, float %lo, float %hi) #0 {
  %c_lo = fcmp olt float %x, %lo
  %t1   = select i1  %c_lo, float %lo, float %x
  %c_hi = fcmp ogt float %t1, %hi
  %t2   = select i1 %c_hi, float %hi, float %t1
  ret float %t2
}

define <8 x float> @fast_sigmoid_v8f32(<8 x float> %g) #0 {
  %ng    = fneg <8 x float> %g
  %ng_c  = call <8 x float> @clamp_v8f32(<8 x float> %ng, float -80.0, float 80.0)
  %ex    = call <8 x float> @fast_exp_v8f32(<8 x float> %ng_c)
  %den   = fadd <8 x float> %ex, splat (float 1.0)
  %sig   = fdiv <8 x float> splat (float 1.0), %den
  ret <8 x float> %sig
}

define float @fast_sigmoid_f32(float %g) #0 {
  %ng    = fneg float %g
  %ng_c  = call float @clamp_f32(float %ng, float -80.0, float 80.0)
  %ex    = call float @fast_exp_s(float %ng_c)
  %den   = fadd float %ex,  1.0
  %sig   = fdiv float 1.0, %den
  ret float %sig
}

define { <8 x float>, <8 x float> } @fast_sincos_v8(<8 x float> %vtheta) {
  
  %ftheta    = fmul <8 x float> %vtheta, splat (float 0x1.45f306p-2) ; 1/PI
  %n         = call <8 x float> @llvm.roundeven.v8f32(<8 x float> %ftheta)
  %r0        = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %n, <8 x float> splat (float -0x1.92p+1), <8 x float> %vtheta)
  %r1        = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %n, <8 x float> splat (float -0x1.fb5444p-11), <8 x float> %r0)

  
  %x2        = fmul <8 x float> %r1, %r1
  %x4        = fmul <8 x float> %x2, %x2
  %x6        = fmul <8 x float> %x4, %x2

  ; sin(r1) polynomial
  %s.a2      = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %x2, <8 x float> splat (float -1.66666666666666019037e-01), <8 x float> splat (float 1.0))
  %s.a4      = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %x4, <8 x float> splat (float  8.33333333332248946124e-03), <8 x float> %s.a2)
  %s.a6      = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %x6, <8 x float> splat (float -1.98412698298579493134e-04), <8 x float> %s.a4)
  %usin      = fmul <8 x float> %r1, %s.a6

  ; cos(r1) polynomial
  %c.a2      = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %x2, <8 x float> splat (float -5.00000000000000000000e-01), <8 x float> splat (float 1.0))
  %c.a4      = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %x4, <8 x float> splat (float  4.16666666666666054429e-02), <8 x float> %c.a2)
  %ucos      = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %x6, <8 x float> splat (float -1.38888888888741095749e-03), <8 x float> %c.a4)

  ; Shared quadrant sign flip
  %n_i32     = fptosi <8 x float> %n to <8 x i32>
  %sign_mask = shl <8 x i32> %n_i32, splat (i32 31)

  %usin_i32  = bitcast <8 x float> %usin to <8 x i32>
  %sin_i32   = xor <8 x i32> %usin_i32, %sign_mask
  %sin_res   = bitcast <8 x i32> %sin_i32 to <8 x float>

  %ucos_i32  = bitcast <8 x float> %ucos to <8 x i32>
  %cos_i32   = xor <8 x i32> %ucos_i32, %sign_mask
  %cos_res   = bitcast <8 x i32> %cos_i32 to <8 x float>

  %pair0     = insertvalue { <8 x float>, <8 x float> } poison, <8 x float> %sin_res, 0
  %pair1     = insertvalue { <8 x float>, <8 x float> } %pair0, <8 x float> %cos_res, 1
  ret { <8 x float>, <8 x float> } %pair1
}

define { float, float } @fast_sincos_s(float %vtheta) {
  
  %ftheta    = fmul float %vtheta,  0x1.45f306p-2 ; 1/PI
  %n         = call float @llvm.roundeven.f32(float %ftheta)
  %r0        = call float @llvm.fmuladd.f32(float %n, float -0x1.92p+1, float %vtheta)
  %r1        = call float @llvm.fmuladd.f32(float %n, float -0x1.fb5444p-11, float %r0)

  
  %x2        = fmul float %r1, %r1
  %x4        = fmul float %x2, %x2
  %x6        = fmul float %x4, %x2

  ; sin(r1) polynomial
  %s.a2      = call float @llvm.fmuladd.f32(float %x2, float -1.66666666666666019037e-01, float 1.0)
  %s.a4      = call float @llvm.fmuladd.f32(float %x4, float  8.33333333332248946124e-03, float %s.a2)
  %s.a6      = call float @llvm.fmuladd.f32(float %x6, float -1.98412698298579493134e-04, float %s.a4)
  %usin      = fmul float %r1, %s.a6

  ; cos(r1) polynomial
  %c.a2      = call float @llvm.fmuladd.f32(float %x2, float -5.00000000000000000000e-01, float 1.0)
  %c.a4      = call float @llvm.fmuladd.f32(float %x4, float 4.16666666666666054429e-02, float %c.a2)
  %ucos      = call float @llvm.fmuladd.f32(float %x6, float -1.38888888888741095749e-03, float %c.a4)

  ; Shared quadrant sign flip
  %n_i32     = fptosi float %n to i32
  %sign_mask = shl i32 %n_i32,  31

  %usin_i32  = bitcast float %usin to i32
  %sin_i32   = xor i32 %usin_i32, %sign_mask
  %sin_res   = bitcast i32 %sin_i32 to float

  %ucos_i32  = bitcast float %ucos to i32
  %cos_i32   = xor i32 %ucos_i32, %sign_mask
  %cos_res   = bitcast i32 %cos_i32 to float

  %pair0     = insertvalue { float, float } poison, float %sin_res, 0
  %pair1     = insertvalue { float, float } %pair0, float %cos_res, 1
  ret { float, float } %pair1
}


attributes #0 = { "target-features"="+avx2,+fma" }