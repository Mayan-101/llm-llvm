target triple = "x86_64-pc-linux-gnu"
declare <8 x float> @llvm.roundeven.v8f32(<8 x float>)
declare <8 x float> @llvm.minnum.v8f32(<8 x float>, <8 x float>)
declare <8 x float> @llvm.maxnum.v8f32(<8 x float>, <8 x float>)

define <8 x float> @fast_exp_v8f32(<8 x float> %x) {
entry:
  %x_hi = call fast <8 x float> @llvm.minnum.v8f32(<8 x float> %x, <8 x float> splat (float 88.3762626647949))
  %x_c  = call fast <8 x float> @llvm.maxnum.v8f32(<8 x float> %x_hi, <8 x float> splat (float -87.3365447505531))

  %fx = fmul fast <8 x float> %x_c, splat (float 0x3FF7154760000000)
  %n  = call fast <8 x float> @llvm.roundeven.v8f32(<8 x float> %fx)

  %t1 = fmul fast <8 x float> %n, splat (float 0.693145751953125)
  %r1 = fsub fast <8 x float> %x_c, %t1
  %t2 = fmul fast <8 x float> %n, splat (float 1.428606765330187e-06)
  %r  = fsub fast <8 x float> %r1, %t2

  %m1 = fmul fast <8 x float> %r, splat (float 0x3F81111120000000)
  %p1 = fadd fast <8 x float> %m1, splat (float 0x3FA5555560000000)

  %m2 = fmul fast <8 x float> %r, %p1
  %p2 = fadd fast <8 x float> %m2, splat (float 0x3FC5555560000000)

  %m3 = fmul fast <8 x float> %r, %p2
  %p3 = fadd fast <8 x float> %m3, splat (float 0.5)

  %m4 = fmul fast <8 x float> %r, %p3
  %p4 = fadd fast <8 x float> %m4, splat (float 1.0)

  %m5    = fmul fast <8 x float> %r, %p4
  %exp_r = fadd fast <8 x float> %m5, splat (float 1.0)

  %n_i32     = fptosi <8 x float> %n to <8 x i32>
  %biased    = add <8 x i32> %n_i32, splat (i32 127)
  %pow2_bits = shl <8 x i32> %biased, splat (i32 23)
  %pow2      = bitcast <8 x i32> %pow2_bits to <8 x float>

  %res = fmul fast <8 x float> %exp_r, %pow2
  ret <8 x float> %res
}
