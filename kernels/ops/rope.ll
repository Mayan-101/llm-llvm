target triple = "x86_64-pc-linux-gnu"

declare <8 x float> @llvm.fmuladd.v8f32(<8 x float>, <8 x float>, <8 x float>)
declare float @llvm.fmuladd.f32(float, float, float)

; 
; In-place Partial NeoX (split-half) RoPE
;   x           : base pointer to Q or K tensor
;   cos_tab     : [N, rotary_dim/2] row-major (for decode, pass cos_cache + pos*half)
;   sin_tab     : [N, rotary_dim/2] row-major (for decode, pass sin_cache + pos*half)
;   N           : number of tokens (1 for decode)
;   n_heads     : number of heads to rotate
;   tok_stride  : float stride between token t and t+1
;   head_stride : float stride between head h and h+1
;   rotary_dim  : even number of rotated channels (64 for Qwen3.5-0.8B);
;                 channels >= rotary_dim are left untouched
; 
define void @rope_apply_neox(
    ptr noalias %x,
    ptr noalias readonly %cos_tab,
    ptr noalias readonly %sin_tab,
    i64 %N,
    i64 %n_heads,
    i64 %tok_stride,
    i64 %head_stride,
    i64 %rotary_dim) #0 {
entry:
  %n_ok   = icmp sgt i64 %N, 0
  %h_ok   = icmp sgt i64 %n_heads, 0
  %r_ge2  = icmp sge i64 %rotary_dim, 2
  %r_odd  = and i64 %rotary_dim, 1
  %r_even = icmp eq i64 %r_odd, 0
  %ok1    = and i1 %n_ok, %h_ok
  %ok2    = and i1 %ok1,  %r_ge2
  %ok3    = and i1 %ok2,  %r_even
  br i1 %ok3, label %setup, label %exit

setup:
  %half  = lshr i64 %rotary_dim, 1
  %half8 = and i64 %half, -8
  br label %t.header

t.header:
  %t     = phi i64 [ 0, %setup ], [ %t.next, %t.latch ]
  %tcond = icmp slt i64 %t, %N
  br i1 %tcond, label %t.prep, label %exit

t.prep:
  %cs_off  = mul i64 %t, %half
  %cos_row = getelementptr inbounds float, ptr %cos_tab, i64 %cs_off
  %sin_row = getelementptr inbounds float, ptr %sin_tab, i64 %cs_off
  %tok_off = mul i64 %t, %tok_stride
  %x_tok   = getelementptr inbounds float, ptr %x, i64 %tok_off
  br label %h.header

h.header:
  %h     = phi i64 [ 0, %t.prep ], [ %h.next, %h.latch ]
  %hcond = icmp slt i64 %h, %n_heads
  br i1 %hcond, label %h.prep, label %t.latch

h.prep:
  %h_off = mul i64 %h, %head_stride
  %x_lo  = getelementptr inbounds float, ptr %x_tok, i64 %h_off
  %x_hi  = getelementptr inbounds float, ptr %x_lo,  i64 %half
  br label %v.header

; Vectorized 8-pair loop (4 iterations for Qwen3.5 rotary_dim=64)
v.header:
  %i     = phi i64 [ 0, %h.prep ], [ %i.next, %v.body ]
  %vcond = icmp slt i64 %i, %half8
  br i1 %vcond, label %v.body, label %s.header

v.body:
  %p_lo   = getelementptr inbounds float, ptr %x_lo,    i64 %i
  %p_hi   = getelementptr inbounds float, ptr %x_hi,    i64 %i
  %p_c    = getelementptr inbounds float, ptr %cos_row, i64 %i
  %p_s    = getelementptr inbounds float, ptr %sin_row, i64 %i

  %x1     = load <8 x float>, ptr %p_lo, align 4
  %x2     = load <8 x float>, ptr %p_hi, align 4
  %cv     = load <8 x float>, ptr %p_c,  align 4
  %sv     = load <8 x float>, ptr %p_s,  align 4

  ; out_lo = x1 * cos - x2 * sin  (lowers to vmulps + vfnmadd231ps)
  %x1_c   = fmul <8 x float> %x1, %cv
  %neg_x2 = fneg <8 x float> %x2
  %out_lo = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %neg_x2, <8 x float> %sv, <8 x float> %x1_c)

  ; out_hi = x2 * cos + x1 * sin  (lowers to vmulps + vfmadd231ps)
  %x2_c   = fmul <8 x float> %x2, %cv
  %out_hi = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %x1, <8 x float> %sv, <8 x float> %x2_c)

  store <8 x float> %out_lo, ptr %p_lo, align 4
  store <8 x float> %out_hi, ptr %p_hi, align 4

  %i.next = add i64 %i, 8
  br label %v.header

; Scalar remainder if (rotary_dim / 2) % 8 != 0
s.header:
  %i1    = phi i64 [ %i, %v.header ], [ %i1.next, %s.body ]
  %scond = icmp slt i64 %i1, %half
  br i1 %scond, label %s.body, label %h.latch

s.body:
  %sp_lo   = getelementptr inbounds float, ptr %x_lo,    i64 %i1
  %sp_hi   = getelementptr inbounds float, ptr %x_hi,    i64 %i1
  %sp_c    = getelementptr inbounds float, ptr %cos_row, i64 %i1
  %sp_s    = getelementptr inbounds float, ptr %sin_row, i64 %i1

  %sx1     = load float, ptr %sp_lo, align 4
  %sx2     = load float, ptr %sp_hi, align 4
  %sc      = load float, ptr %sp_c,  align 4
  %ss      = load float, ptr %sp_s,  align 4

  %sx1_c   = fmul float %sx1, %sc
  %sneg_x2 = fneg float %sx2
  %sout_lo = call float @llvm.fmuladd.f32(float %sneg_x2, float %ss, float %sx1_c)

  %sx2_c   = fmul float %sx2, %sc
  %sout_hi = call float @llvm.fmuladd.f32(float %sx1, float %ss, float %sx2_c)

  store float %sout_lo, ptr %sp_lo, align 4
  store float %sout_hi, ptr %sp_hi, align 4

  %i1.next = add i64 %i1, 1
  br label %s.header

h.latch:
  %h.next = add i64 %h, 1
  br label %h.header

t.latch:
  %t.next = add i64 %t, 1
  br label %t.header

exit:
  ret void
}

attributes #0 = { "target-features"="+avx2,+fma" }