target triple = "x86_64-pc-linux-gnu"


; Transpose src[rows, cols] -> dst[cols, rows]
define void @transpose_2d(ptr noalias readonly %src, ptr noalias writeonly %dst, i64 %rows, i64 %cols) #0 {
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

; In-place row scaling: mat[r, :] *= scales[r] (skips rows where scale == 1.0)
define void @scale_rows_inplace(ptr noalias %mat, ptr noalias readonly %scales, i64 %rows, i64 %cols) #0 {
entry:
  %cols8 = and i64 %cols, -8
  br label %r.header

r.header:
  %r     = phi i64 [ 0, %entry ], [ %r.next, %r.latch ]
  %rcond = icmp slt i64 %r, %rows
  br i1 %rcond, label %r.prep, label %exit

r.prep:
  %sc_p  = getelementptr inbounds float, ptr %scales, i64 %r
  %sc    = load float, ptr %sc_p, align 4
  %is_1  = fcmp oeq float %sc, 1.0
  br i1 %is_1, label %r.latch, label %v.prep

v.prep:
  %sc_ins  = insertelement <8 x float> poison, float %sc, i32 0
  %sc_vec  = shufflevector <8 x float> %sc_ins, <8 x float> poison, <8 x i32> zeroinitializer
  %row_off = mul i64 %r, %cols
  %row_p   = getelementptr inbounds float, ptr %mat, i64 %row_off
  br label %v.header

v.header:
  %j     = phi i64 [ 0, %v.prep ], [ %j.next, %v.body ]
  %vcond = icmp slt i64 %j, %cols8
  br i1 %vcond, label %v.body, label %s.header

v.body:
  %p      = getelementptr inbounds float, ptr %row_p, i64 %j
  %v      = load <8 x float>, ptr %p, align 4
  %res    = fmul <8 x float> %v, %sc_vec
  store <8 x float> %res, ptr %p, align 4
  %j.next = add i64 %j, 8
  br label %v.header

s.header:
  %j1    = phi i64 [ %j, %v.header ], [ %j1.next, %s.body ]
  %scond = icmp slt i64 %j1, %cols
  br i1 %scond, label %s.body, label %r.latch

s.body:
  %p1      = getelementptr inbounds float, ptr %row_p, i64 %j1
  %v1      = load float, ptr %p1, align 4
  %res1    = fmul float %v1, %sc
  store float %res1, ptr %p1, align 4
  %j1.next = add i64 %j1, 1
  br label %s.header

r.latch:
  %r.next = add i64 %r, 1
  br label %r.header

exit:
  ret void
}

; Helper: dst[r, :] = scales[r] * src[r, :]

define void @scale_rows(ptr noalias readonly %src, ptr noalias readonly %scales, ptr noalias writeonly %dst, i64 %rows, i64 %cols) #0 {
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

define  void @scale_cols_inplace(ptr noalias %mat, ptr noalias readonly %scales, i64 %rows, i64 %cols) #0 {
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

define  void @scale_buf_inplace(ptr noalias %buf, float %s, i64 %len) #0 {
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

