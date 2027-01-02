target triple = "x86_64-pc-linux-gnu"

declare <8 x float> @llvm.fmuladd.v8f32(<8 x float>, <8 x float>, <8 x float>)
declare float @llvm.fmuladd.f32(float, float, float)
declare { <8 x float>, <8 x float> } @fast_sincos_v8(<8 x float>)
declare { float, float } @fast_sincos_s(float)
declare float @fast_log_f32(float)
declare float @fast_exp_s(float)

define void @init_rope(ptr noalias %cos_tab, ptr noalias %sin_tab, i64 %max_seq, i64 %rope_dim, float %rope_theta) #0 {
entry:
  %half     = ashr i64 %rope_dim, 1
  %has_work = icmp sgt i64 %half, 0
  br i1 %has_work, label %alloc_inv_freq, label %exit

alloc_inv_freq:
  %inv_freq      = alloca float, i64 %half, align 32
  %log_theta     = call float @fast_log_f32(float %rope_theta)
  %neg_log_theta = fneg float %log_theta
  %dim_f         = sitofp i64 %rope_dim to float
  %inv_dim       = fdiv float 2.0, %dim_f
  %step_exp      = fmul float %inv_dim, %neg_log_theta
  br label %freq_loop

freq_loop:
  %fi       = phi i64 [ 0, %alloc_inv_freq ], [ %fi.next, %freq_loop ]
  %fi_f     = sitofp i64 %fi to float
  %exponent = fmul float %fi_f, %step_exp
  %val_f    = call float @fast_exp_s(float %exponent)

  %freq_dst = getelementptr inbounds float, ptr %inv_freq, i64 %fi
  store float %val_f, ptr %freq_dst, align 4

  %fi.next  = add nuw nsw i64 %fi, 1
  %f_cond   = icmp slt i64 %fi.next, %half
  br i1 %f_cond, label %freq_loop, label %pos_check

pos_check:
  %has_seq  = icmp sgt i64 %max_seq, 0
  %vec_end  = and i64 %half, -8
  br i1 %has_seq, label %pos_loop, label %exit

pos_loop:
  %p        = phi i64 [ 0, %pos_check ], [ %p.next, %pos_latch ]
  %row_off  = mul nsw i64 %p, %half
  %cos_row  = getelementptr inbounds float, ptr %cos_tab, i64 %row_off
  %sin_row  = getelementptr inbounds float, ptr %sin_tab, i64 %row_off

  %p_f      = sitofp i64 %p to float
  %p_ins    = insertelement <8 x float> poison, float %p_f, i32 0
  %vp       = shufflevector <8 x float> %p_ins, <8 x float> poison, <8 x i32> zeroinitializer

  %do_vec   = icmp sgt i64 %vec_end, 0
  br i1 %do_vec, label %vec_loop, label %tail_check

vec_loop:
  %iv       = phi i64 [ 0, %pos_loop ], [ %iv.next, %vec_loop ]
  %vf_ptr   = getelementptr inbounds float, ptr %inv_freq, i64 %iv
  %vfreq    = load <8 x float>, ptr %vf_ptr, align 32
  %vang     = fmul <8 x float> %vp, %vfreq
  %sc_v     = call { <8 x float>, <8 x float> } @fast_sincos_v8(<8 x float> %vang)
  %vsin     = extractvalue { <8 x float>, <8 x float> } %sc_v, 0
  %vcos     = extractvalue { <8 x float>, <8 x float> } %sc_v, 1
  %vcos_ptr = getelementptr inbounds float, ptr %cos_row, i64 %iv
  %vsin_ptr = getelementptr inbounds float, ptr %sin_row, i64 %iv
  store <8 x float> %vcos, ptr %vcos_ptr, align 4
  store <8 x float> %vsin, ptr %vsin_ptr, align 4
  %iv.next  = add nuw nsw i64 %iv, 8
  %v_cond   = icmp slt i64 %iv.next, %vec_end
  br i1 %v_cond, label %vec_loop, label %tail_check

tail_check:
  %has_tail = icmp slt i64 %vec_end, %half
  br i1 %has_tail, label %tail_loop, label %pos_latch

tail_loop:
  %it       = phi i64 [ %vec_end, %tail_check ], [ %it.next, %tail_loop ]
  %sf_ptr   = getelementptr inbounds float, ptr %inv_freq, i64 %it
  %sfreq    = load float, ptr %sf_ptr, align 4
  %sang     = fmul float %p_f, %sfreq
  %sc_s     = call { float, float } @fast_sincos_s(float %sang)
  %ssin     = extractvalue { float, float } %sc_s, 0
  %scos     = extractvalue { float, float } %sc_s, 1
  %scos_ptr = getelementptr inbounds float, ptr %cos_row, i64 %it
  %ssin_ptr = getelementptr inbounds float, ptr %sin_row, i64 %it
  store float %scos, ptr %scos_ptr, align 4
  store float %ssin, ptr %ssin_ptr, align 4
  %it.next  = add nuw nsw i64 %it, 1
  %t_cond   = icmp slt i64 %it.next, %half
  br i1 %t_cond, label %tail_loop, label %pos_latch

pos_latch:
  %p.next   = add nuw nsw i64 %p, 1
  %p_cond   = icmp slt i64 %p.next, %max_seq
  br i1 %p_cond, label %pos_loop, label %exit

exit:
  ret void
}

define void @rope_apply_head_v8(ptr noalias %q, ptr noalias %k, ptr noalias readonly %inv_freq, i64 %pos, i64 %half_dim) {
entry:
  %pos_f       = sitofp i64 %pos to float
  %pos_ins     = insertelement <8 x float> poison, float %pos_f, i64 0
  %vpos        = shufflevector <8 x float> %pos_ins, <8 x float> poison, <8 x i32> zeroinitializer
  %cmp_init    = icmp slt i64 0, %half_dim
  br i1 %cmp_init, label %loop, label %exit

loop:
  %i           = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %i_hi        = add nuw nsw i64 %i, %half_dim

  ; 1. Compute angle = pos * inv_freq[i..i+7] and get sin/cos
  %freq_ptr    = getelementptr inbounds float, ptr %inv_freq, i64 %i
  %vfreq       = load <8 x float>, ptr %freq_ptr, align 4
  %vtheta      = fmul <8 x float> %vpos, %vfreq
  %sc          = call { <8 x float>, <8 x float> } @fast_sincos_v8(<8 x float> %vtheta)
  %vsin        = extractvalue { <8 x float>, <8 x float> } %sc, 0
  %vcos        = extractvalue { <8 x float>, <8 x float> } %sc, 1
  %neg_vsin    = fneg <8 x float> %vsin

  ; 2. Rotate Q: [q0, q1] -> [q0*cos - q1*sin, q0*sin + q1*cos]
  %q0_ptr      = getelementptr inbounds float, ptr %q, i64 %i
  %q1_ptr      = getelementptr inbounds float, ptr %q, i64 %i_hi
  %q0          = load <8 x float>, ptr %q0_ptr, align 4
  %q1          = load <8 x float>, ptr %q1_ptr, align 4

  %q0_cos      = fmul <8 x float> %q0, %vcos
  %q0_rot      = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %q1, <8 x float> %neg_vsin, <8 x float> %q0_cos)
  %q1_cos      = fmul <8 x float> %q1, %vcos
  %q1_rot      = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %q0, <8 x float> %vsin, <8 x float> %q1_cos)

  store <8 x float> %q0_rot, ptr %q0_ptr, align 4
  store <8 x float> %q1_rot, ptr %q1_ptr, align 4

  ; 3. Rotate K: [k0, k1] -> [k0*cos - k1*sin, k0*sin + k1*cos]
  %k0_ptr      = getelementptr inbounds float, ptr %k, i64 %i
  %k1_ptr      = getelementptr inbounds float, ptr %k, i64 %i_hi
  %k0          = load <8 x float>, ptr %k0_ptr, align 4
  %k1          = load <8 x float>, ptr %k1_ptr, align 4

  %k0_cos      = fmul <8 x float> %k0, %vcos
  %k0_rot      = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %k1, <8 x float> %neg_vsin, <8 x float> %k0_cos)
  %k1_cos      = fmul <8 x float> %k1, %vcos
  %k1_rot      = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %k0, <8 x float> %vsin, <8 x float> %k1_cos)

  store <8 x float> %k0_rot, ptr %k0_ptr, align 4
  store <8 x float> %k1_rot, ptr %k1_ptr, align 4

  ; 4. Advance by 8 pairs (16 floats)
  %i.next      = add nuw nsw i64 %i, 8
  %cond        = icmp slt i64 %i.next, %half_dim
  br i1 %cond, label %loop, label %exit

exit:
  ret void
}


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