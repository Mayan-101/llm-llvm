target triple = "x86_64-pc-linux-gnu"

define void @embedding_lookup_f32(
    ptr noalias readonly %table,
    ptr noalias readonly %tokens,
    ptr noalias writeonly %out,
    i64 %N,
    i64 %dim) #0 {
entry:
  %n_ok = icmp sgt i64 %N, 0
  %d_ok = icmp sgt i64 %dim, 0
  %ok   = and i1 %n_ok, %d_ok
  br i1 %ok, label %setup, label %exit

setup:
  %dim32 = and i64 %dim, -32
  %dim8  = and i64 %dim, -8
  br label %t.header

t.header:
  %t     = phi i64 [ 0, %setup ], [ %t.next, %t.latch ]
  %tcond = icmp slt i64 %t, %N
  br i1 %tcond, label %t.prep, label %exit

t.prep:
  %tok_p   = getelementptr inbounds i32, ptr %tokens, i64 %t
  %tok32   = load i32, ptr %tok_p, align 4
  %tok64   = sext i32 %tok32 to i64
  %src_off = mul i64 %tok64, %dim
  %dst_off = mul i64 %t, %dim
  %src_row = getelementptr inbounds float, ptr %table, i64 %src_off
  %dst_row = getelementptr inbounds float, ptr %out,   i64 %dst_off
  br label %c32.header

c32.header:
  %j32     = phi i64 [ 0, %t.prep ], [ %j32.next, %c32.body ]
  %c32cond = icmp slt i64 %j32, %dim32
  br i1 %c32cond, label %c32.body, label %c8.header

c32.body:
  %s0 = getelementptr inbounds float, ptr %src_row, i64 %j32
  %s1 = getelementptr inbounds float, ptr %s0, i64 8
  %s2 = getelementptr inbounds float, ptr %s0, i64 16
  %s3 = getelementptr inbounds float, ptr %s0, i64 24
  %d0 = getelementptr inbounds float, ptr %dst_row, i64 %j32
  %d1 = getelementptr inbounds float, ptr %d0, i64 8
  %d2 = getelementptr inbounds float, ptr %d0, i64 16
  %d3 = getelementptr inbounds float, ptr %d0, i64 24
  %v0 = load <8 x float>, ptr %s0, align 4
  %v1 = load <8 x float>, ptr %s1, align 4
  %v2 = load <8 x float>, ptr %s2, align 4
  %v3 = load <8 x float>, ptr %s3, align 4
  store <8 x float> %v0, ptr %d0, align 4
  store <8 x float> %v1, ptr %d1, align 4
  store <8 x float> %v2, ptr %d2, align 4
  store <8 x float> %v3, ptr %d3, align 4
  %j32.next = add i64 %j32, 32
  br label %c32.header

c8.header:
  %j8     = phi i64 [ %j32, %c32.header ], [ %j8.next, %c8.body ]
  %c8cond = icmp slt i64 %j8, %dim8
  br i1 %c8cond, label %c8.body, label %c1.header

c8.body:
  %s8      = getelementptr inbounds float, ptr %src_row, i64 %j8
  %d8      = getelementptr inbounds float, ptr %dst_row, i64 %j8
  %v8      = load <8 x float>, ptr %s8, align 4
  store <8 x float> %v8, ptr %d8, align 4
  %j8.next = add i64 %j8, 8
  br label %c8.header

c1.header:
  %j1     = phi i64 [ %j8, %c8.header ], [ %j1.next, %c1.body ]
  %c1cond = icmp slt i64 %j1, %dim
  br i1 %c1cond, label %c1.body, label %t.latch

c1.body:
  %s1p     = getelementptr inbounds float, ptr %src_row, i64 %j1
  %d1p     = getelementptr inbounds float, ptr %dst_row, i64 %j1
  %vs      = load float, ptr %s1p, align 4
  store float %vs, ptr %d1p, align 4
  %j1.next = add i64 %j1, 1
  br label %c1.header

t.latch:
  %t.next = add i64 %t, 1
  br label %t.header

exit:
  ret void
}

attributes #0 = { "target-features"="+avx2,+fma" }