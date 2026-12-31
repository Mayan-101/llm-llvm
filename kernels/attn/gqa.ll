target triple = "x86_64-pc-linux-gnu"

declare void @pool_init(i64)
declare void @pool_dispatch(ptr, ptr)

declare void @GatedFlashAttnPrefillHead(
    ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64, float, i64, i64, i64)
declare void @GatedFlashAttnDecodeHead(
    ptr, ptr, ptr, ptr, ptr, i64, i64, float, i64)
declare void @DeltaNetPrefillHead(
    ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64)
declare void @DeltaNetDecodeHead(
    ptr, ptr, ptr, ptr, ptr, float, float, i64)

%GatedPrefillCtx = type { ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, float }
%GatedDecodeCtx  = type { ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64, i64, float }
%DeltaPrefillCtx = type { ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64, i64 }
%DeltaDecodeCtx  = type { ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64 }

; 
; GQA Gated FlashAttention Prefill
;   Q, G (nullable), O : [n_q_heads, Nq, d]
;   K, V               : [n_kv_heads, kv_cap, d]  (active tokens = Nkv <= kv_cap)
; 
define internal void @gated_prefill_job(i64 %tid, i64 %T, ptr %ctx) {
entry:
  %Q          = load ptr,   ptr %ctx, align 8
  %p1         = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 1
  %G          = load ptr,   ptr %p1, align 8
  %p2         = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 2
  %K          = load ptr,   ptr %p2, align 8
  %p3         = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 3
  %V          = load ptr,   ptr %p3, align 8
  %p4         = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 4
  %O          = load ptr,   ptr %p4, align 8
  %p5         = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 5
  %Nq         = load i64,   ptr %p5, align 8
  %p6         = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 6
  %Nkv        = load i64,   ptr %p6, align 8
  %p7         = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 7
  %kv_cap     = load i64,   ptr %p7, align 8
  %p8         = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 8
  %d          = load i64,   ptr %p8, align 8
  %p9         = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 9
  %pos_offset = load i64,   ptr %p9, align 8
  %p10        = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 10
  %n_q_heads  = load i64,   ptr %p10, align 8
  %p11        = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 11
  %group_size = load i64,   ptr %p11, align 8
  %p12        = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 12
  %Br         = load i64,   ptr %p12, align 8
  %p13        = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 13
  %Bc         = load i64,   ptr %p13, align 8
  %p14        = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 14
  %scale      = load float, ptr %p14, align 4

  %has_g     = icmp ne ptr %G, null
  %q_stride  = mul i64 %Nq, %d
  %kv_stride = mul i64 %kv_cap, %d
  br label %h.header

h.header:
  %h     = phi i64 [ %tid, %entry ], [ %h.next, %h.body ]
  %hcond = icmp slt i64 %h, %n_q_heads
  br i1 %hcond, label %h.body, label %exit

h.body:
  %h_kv   = sdiv i64 %h, %group_size
  %q_off  = mul i64 %h, %q_stride
  %kv_off = mul i64 %h_kv, %kv_stride
  %Qh     = getelementptr inbounds float, ptr %Q, i64 %q_off
  %Gh_raw = getelementptr float,          ptr %G, i64 %q_off
  %Gh     = select i1 %has_g, ptr %Gh_raw, ptr null
  %Kh     = getelementptr inbounds float, ptr %K, i64 %kv_off
  %Vh     = getelementptr inbounds float, ptr %V, i64 %kv_off
  %Oh     = getelementptr inbounds float, ptr %O, i64 %q_off
  call void @GatedFlashAttnPrefillHead(
      ptr %Qh, ptr %Gh, ptr %Kh, ptr %Vh, ptr %Oh,
      i64 %Nq, i64 %Nkv, i64 %d, i64 %pos_offset, float %scale,
      i64 %Br, i64 %Bc, i64 1)
  %h.next = add i64 %h, %T
  br label %h.header

exit:
  ret void
}

define void @GatedFlashAttnPrefillGQA(
    ptr noalias readonly %Q,
    ptr noalias readonly %G,
    ptr noalias readonly %K,
    ptr noalias readonly %V,
    ptr noalias writeonly %O,
    i64 %Nq, i64 %Nkv, i64 %kv_cap, i64 %d, i64 %pos_offset,
    i64 %n_q_heads, i64 %n_kv_heads,
    float %scale, i64 %Br, i64 %Bc, i64 %nthreads) {
entry:
  %ok_q  = icmp sgt i64 %n_q_heads, 0
  %ok_kv = icmp sgt i64 %n_kv_heads, 0
  %ok    = and i1 %ok_q, %ok_kv
  br i1 %ok, label %run, label %exit

run:
  %group_size = sdiv i64 %n_q_heads, %n_kv_heads
  %ctx = alloca %GatedPrefillCtx, align 8
  %f0  = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 0
  %f1  = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 1
  %f2  = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 2
  %f3  = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 3
  %f4  = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 4
  %f5  = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 5
  %f6  = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 6
  %f7  = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 7
  %f8  = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 8
  %f9  = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 9
  %f10 = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 10
  %f11 = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 11
  %f12 = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 12
  %f13 = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 13
  %f14 = getelementptr inbounds %GatedPrefillCtx, ptr %ctx, i64 0, i32 14
  store ptr   %Q,          ptr %f0,  align 8
  store ptr   %G,          ptr %f1,  align 8
  store ptr   %K,          ptr %f2,  align 8
  store ptr   %V,          ptr %f3,  align 8
  store ptr   %O,          ptr %f4,  align 8
  store i64   %Nq,         ptr %f5,  align 8
  store i64   %Nkv,        ptr %f6,  align 8
  store i64   %kv_cap,     ptr %f7,  align 8
  store i64   %d,          ptr %f8,  align 8
  store i64   %pos_offset, ptr %f9,  align 8
  store i64   %n_q_heads,  ptr %f10, align 8
  store i64   %group_size, ptr %f11, align 8
  store i64   %Br,         ptr %f12, align 8
  store i64   %Bc,         ptr %f13, align 8
  store float %scale,      ptr %f14, align 4

  %multi = icmp sgt i64 %nthreads, 1
  br i1 %multi, label %mt, label %st

st:
  call void @gated_prefill_job(i64 0, i64 1, ptr %ctx)
  br label %exit

mt:
  call void @pool_init(i64 %nthreads)
  call void @pool_dispatch(ptr @gated_prefill_job, ptr %ctx)
  br label %exit

exit:
  ret void
}

; 
; GQA Gated FlashAttention Decode
;   Q, G (nullable), O : [n_q_heads, d]
;   K_cache, V_cache   : [n_kv_heads, kv_cap, d]  (active tokens = Nkv <= kv_cap)
; 
define internal void @gated_decode_job(i64 %tid, i64 %T, ptr %ctx) {
entry:
  %Q          = load ptr,   ptr %ctx, align 8
  %p1         = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 1
  %G          = load ptr,   ptr %p1, align 8
  %p2         = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 2
  %K          = load ptr,   ptr %p2, align 8
  %p3         = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 3
  %V          = load ptr,   ptr %p3, align 8
  %p4         = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 4
  %O          = load ptr,   ptr %p4, align 8
  %p5         = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 5
  %Nkv        = load i64,   ptr %p5, align 8
  %p6         = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 6
  %kv_cap     = load i64,   ptr %p6, align 8
  %p7         = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 7
  %d          = load i64,   ptr %p7, align 8
  %p8         = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 8
  %n_q_heads  = load i64,   ptr %p8, align 8
  %p9         = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 9
  %group_size = load i64,   ptr %p9, align 8
  %p10        = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 10
  %Bc         = load i64,   ptr %p10, align 8
  %p11        = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 11
  %scale      = load float, ptr %p11, align 4

  %has_g     = icmp ne ptr %G, null
  %kv_stride = mul i64 %kv_cap, %d
  br label %h.header

h.header:
  %h     = phi i64 [ %tid, %entry ], [ %h.next, %h.body ]
  %hcond = icmp slt i64 %h, %n_q_heads
  br i1 %hcond, label %h.body, label %exit

h.body:
  %h_kv   = sdiv i64 %h, %group_size
  %q_off  = mul i64 %h, %d
  %kv_off = mul i64 %h_kv, %kv_stride
  %Qh     = getelementptr inbounds float, ptr %Q, i64 %q_off
  %Gh_raw = getelementptr float,          ptr %G, i64 %q_off
  %Gh     = select i1 %has_g, ptr %Gh_raw, ptr null
  %Kh     = getelementptr inbounds float, ptr %K, i64 %kv_off
  %Vh     = getelementptr inbounds float, ptr %V, i64 %kv_off
  %Oh     = getelementptr inbounds float, ptr %O, i64 %q_off
  call void @GatedFlashAttnDecodeHead(
      ptr %Qh, ptr %Gh, ptr %Kh, ptr %Vh, ptr %Oh,
      i64 %Nkv, i64 %d, float %scale, i64 %Bc)
  %h.next = add i64 %h, %T
  br label %h.header

exit:
  ret void
}

define void @GatedFlashAttnDecodeGQA(
    ptr noalias readonly %Q,
    ptr noalias readonly %G,
    ptr noalias readonly %K_cache,
    ptr noalias readonly %V_cache,
    ptr noalias writeonly %O,
    i64 %Nkv, i64 %kv_cap, i64 %d,
    i64 %n_q_heads, i64 %n_kv_heads,
    float %scale, i64 %Bc, i64 %nthreads) {
entry:
  %ok_q  = icmp sgt i64 %n_q_heads, 0
  %ok_kv = icmp sgt i64 %n_kv_heads, 0
  %ok    = and i1 %ok_q, %ok_kv
  br i1 %ok, label %run, label %exit

run:
  %group_size = sdiv i64 %n_q_heads, %n_kv_heads
  %ctx = alloca %GatedDecodeCtx, align 8
  %f0  = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 0
  %f1  = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 1
  %f2  = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 2
  %f3  = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 3
  %f4  = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 4
  %f5  = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 5
  %f6  = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 6
  %f7  = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 7
  %f8  = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 8
  %f9  = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 9
  %f10 = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 10
  %f11 = getelementptr inbounds %GatedDecodeCtx, ptr %ctx, i64 0, i32 11
  store ptr   %Q,          ptr %f0,  align 8
  store ptr   %G,          ptr %f1,  align 8
  store ptr   %K_cache,    ptr %f2,  align 8
  store ptr   %V_cache,    ptr %f3,  align 8
  store ptr   %O,          ptr %f4,  align 8
  store i64   %Nkv,        ptr %f5,  align 8
  store i64   %kv_cap,     ptr %f6,  align 8
  store i64   %d,          ptr %f7,  align 8
  store i64   %n_q_heads,  ptr %f8,  align 8
  store i64   %group_size, ptr %f9,  align 8
  store i64   %Bc,         ptr %f10, align 8
  store float %scale,      ptr %f11, align 4

  %multi = icmp sgt i64 %nthreads, 1
  br i1 %multi, label %mt, label %st

st:
  call void @gated_decode_job(i64 0, i64 1, ptr %ctx)
  br label %exit

mt:
  call void @pool_init(i64 %nthreads)
  call void @pool_dispatch(ptr @gated_decode_job, ptr %ctx)
  br label %exit

exit:
  ret void
}

; 
; Multi-Head Gated DeltaNet Prefill
;   S : [n_v_heads, dk, dv]    Q, K : [n_k_heads, N, dk]
;   V, O : [n_v_heads, N, dv]  g, beta : [n_v_heads, N]
; 
define internal void @delta_prefill_job(i64 %tid, i64 %T, ptr %ctx) {
entry:
  %S          = load ptr, ptr %ctx, align 8
  %p1         = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 1
  %Q          = load ptr, ptr %p1, align 8
  %p2         = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 2
  %K          = load ptr, ptr %p2, align 8
  %p3         = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 3
  %V          = load ptr, ptr %p3, align 8
  %p4         = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 4
  %g          = load ptr, ptr %p4, align 8
  %p5         = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 5
  %beta       = load ptr, ptr %p5, align 8
  %p6         = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 6
  %O          = load ptr, ptr %p6, align 8
  %p7         = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 7
  %N          = load i64, ptr %p7, align 8
  %p8         = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 8
  %dk         = load i64, ptr %p8, align 8
  %p9         = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 9
  %dv         = load i64, ptr %p9, align 8
  %p10        = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 10
  %C          = load i64, ptr %p10, align 8
  %p11        = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 11
  %n_v_heads  = load i64, ptr %p11, align 8
  %p12        = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 12
  %group_size = load i64, ptr %p12, align 8

  %s_stride = mul i64 %dk, %dv
  %k_stride = mul i64 %N, %dk
  %v_stride = mul i64 %N, %dv
  br label %h.header

h.header:
  %h     = phi i64 [ %tid, %entry ], [ %h.next, %h.body ]
  %hcond = icmp slt i64 %h, %n_v_heads
  br i1 %hcond, label %h.body, label %exit

h.body:
  %hk    = sdiv i64 %h, %group_size
  %s_off = mul i64 %h, %s_stride
  %k_off = mul i64 %hk, %k_stride
  %v_off = mul i64 %h, %v_stride
  %g_off = mul i64 %h, %N
  %Sh    = getelementptr inbounds float, ptr %S,    i64 %s_off
  %Qh    = getelementptr inbounds float, ptr %Q,    i64 %k_off
  %Kh    = getelementptr inbounds float, ptr %K,    i64 %k_off
  %Vh    = getelementptr inbounds float, ptr %V,    i64 %v_off
  %gh    = getelementptr inbounds float, ptr %g,    i64 %g_off
  %bh    = getelementptr inbounds float, ptr %beta, i64 %g_off
  %Oh    = getelementptr inbounds float, ptr %O,    i64 %v_off
  call void @DeltaNetPrefillHead(
      ptr %Sh, ptr %Qh, ptr %Kh, ptr %Vh, ptr %gh, ptr %bh, ptr %Oh,
      i64 %N, i64 %dk, i64 %dv, i64 %C, i64 1)
  %h.next = add i64 %h, %T
  br label %h.header

exit:
  ret void
}

define void @DeltaNetPrefillMultiHead(
    ptr noalias %S,
    ptr noalias readonly %Q,
    ptr noalias readonly %K,
    ptr noalias readonly %V,
    ptr noalias readonly %g,
    ptr noalias readonly %beta,
    ptr noalias writeonly %O,
    i64 %N, i64 %dk, i64 %dv,
    i64 %n_k_heads, i64 %n_v_heads,
    i64 %C, i64 %nthreads) {
entry:
  %ok_k = icmp sgt i64 %n_k_heads, 0
  %ok_v = icmp sgt i64 %n_v_heads, 0
  %ok   = and i1 %ok_k, %ok_v
  br i1 %ok, label %run, label %exit

run:
  %group_size = sdiv i64 %n_v_heads, %n_k_heads
  %ctx = alloca %DeltaPrefillCtx, align 8
  %f0  = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 0
  %f1  = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 1
  %f2  = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 2
  %f3  = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 3
  %f4  = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 4
  %f5  = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 5
  %f6  = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 6
  %f7  = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 7
  %f8  = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 8
  %f9  = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 9
  %f10 = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 10
  %f11 = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 11
  %f12 = getelementptr inbounds %DeltaPrefillCtx, ptr %ctx, i64 0, i32 12
  store ptr %S,          ptr %f0,  align 8
  store ptr %Q,          ptr %f1,  align 8
  store ptr %K,          ptr %f2,  align 8
  store ptr %V,          ptr %f3,  align 8
  store ptr %g,          ptr %f4,  align 8
  store ptr %beta,       ptr %f5,  align 8
  store ptr %O,          ptr %f6,  align 8
  store i64 %N,          ptr %f7,  align 8
  store i64 %dk,         ptr %f8,  align 8
  store i64 %dv,         ptr %f9,  align 8
  store i64 %C,          ptr %f10, align 8
  store i64 %n_v_heads,  ptr %f11, align 8
  store i64 %group_size, ptr %f12, align 8

  %multi = icmp sgt i64 %nthreads, 1
  br i1 %multi, label %mt, label %st

st:
  call void @delta_prefill_job(i64 0, i64 1, ptr %ctx)
  br label %exit

mt:
  call void @pool_init(i64 %nthreads)
  call void @pool_dispatch(ptr @delta_prefill_job, ptr %ctx)
  br label %exit

exit:
  ret void
}

; 
; Multi-Head Gated DeltaNet Decode
;   S : [n_v_heads, dimk, dimk]   q, k : [n_k_heads, dimk]
;   v, o : [n_v_heads, dimk]      beta, alpha : [n_v_heads]
; 
define internal void @delta_decode_job(i64 %tid, i64 %T, ptr %ctx) {
entry:
  %S          = load ptr, ptr %ctx, align 8
  %p1         = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 1
  %q          = load ptr, ptr %p1, align 8
  %p2         = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 2
  %k          = load ptr, ptr %p2, align 8
  %p3         = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 3
  %v          = load ptr, ptr %p3, align 8
  %p4         = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 4
  %o          = load ptr, ptr %p4, align 8
  %p5         = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 5
  %beta       = load ptr, ptr %p5, align 8
  %p6         = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 6
  %alpha      = load ptr, ptr %p6, align 8
  %p7         = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 7
  %dimk       = load i64, ptr %p7, align 8
  %p8         = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 8
  %n_v_heads  = load i64, ptr %p8, align 8
  %p9         = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 9
  %group_size = load i64, ptr %p9, align 8

  %s_stride = mul i64 %dimk, %dimk
  br label %h.header

h.header:
  %h     = phi i64 [ %tid, %entry ], [ %h.next, %h.body ]
  %hcond = icmp slt i64 %h, %n_v_heads
  br i1 %hcond, label %h.body, label %exit

h.body:
  %hk    = sdiv i64 %h, %group_size
  %s_off = mul i64 %h, %s_stride
  %k_off = mul i64 %hk, %dimk
  %v_off = mul i64 %h, %dimk
  %Sh    = getelementptr inbounds float, ptr %S,     i64 %s_off
  %qh    = getelementptr inbounds float, ptr %q,     i64 %k_off
  %kh    = getelementptr inbounds float, ptr %k,     i64 %k_off
  %vh    = getelementptr inbounds float, ptr %v,     i64 %v_off
  %oh    = getelementptr inbounds float, ptr %o,     i64 %v_off
  %bp    = getelementptr inbounds float, ptr %beta,  i64 %h
  %ap    = getelementptr inbounds float, ptr %alpha, i64 %h
  %bv    = load float, ptr %bp, align 4
  %av    = load float, ptr %ap, align 4
  call void @DeltaNetDecodeHead(
      ptr %Sh, ptr %qh, ptr %kh, ptr %vh, ptr %oh,
      float %bv, float %av, i64 %dimk)
  %h.next = add i64 %h, %T
  br label %h.header

exit:
  ret void
}

define void @DeltaNetDecodeMultiHead(
    ptr noalias %S,
    ptr noalias readonly %q,
    ptr noalias readonly %k,
    ptr noalias readonly %v,
    ptr noalias writeonly %o,
    ptr noalias readonly %beta,
    ptr noalias readonly %alpha,
    i64 %dimk, i64 %n_k_heads, i64 %n_v_heads, i64 %nthreads) {
entry:
  %ok_k = icmp sgt i64 %n_k_heads, 0
  %ok_v = icmp sgt i64 %n_v_heads, 0
  %ok   = and i1 %ok_k, %ok_v
  br i1 %ok, label %run, label %exit

run:
  %group_size = sdiv i64 %n_v_heads, %n_k_heads
  %ctx = alloca %DeltaDecodeCtx, align 8
  %f0  = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 0
  %f1  = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 1
  %f2  = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 2
  %f3  = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 3
  %f4  = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 4
  %f5  = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 5
  %f6  = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 6
  %f7  = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 7
  %f8  = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 8
  %f9  = getelementptr inbounds %DeltaDecodeCtx, ptr %ctx, i64 0, i32 9
  store ptr %S,          ptr %f0, align 8
  store ptr %q,          ptr %f1, align 8
  store ptr %k,          ptr %f2, align 8
  store ptr %v,          ptr %f3, align 8
  store ptr %o,          ptr %f4, align 8
  store ptr %beta,       ptr %f5, align 8
  store ptr %alpha,      ptr %f6, align 8
  store i64 %dimk,       ptr %f7, align 8
  store i64 %n_v_heads,  ptr %f8, align 8
  store i64 %group_size, ptr %f9, align 8

  %multi = icmp sgt i64 %nthreads, 1
  br i1 %multi, label %mt, label %st

st:
  call void @delta_decode_job(i64 0, i64 1, ptr %ctx)
  br label %exit

mt:
  call void @pool_init(i64 %nthreads)
  call void @pool_dispatch(ptr @delta_decode_job, ptr %ctx)
  br label %exit

exit:
  ret void
}