target triple = "x86_64-pc-linux-gnu"

%GemmTask = type { ptr, ptr, ptr, i64, i64, i64, i64, i64, i64 }

@fmt      = constant [5 x i8] c"%f \0A\00", align 1
@usage    = constant [33 x i8] c"Usage: ./mat_mul <NC> <MC> <KC>\0A\00", align 1
@err_args = constant [56 x i8] c"Invalid args: need NC,MC,KC > 0, NC mult 16, MC mult 6\0A\00", align 1


;fused multiply-and-accumulate 
declare <8 x float> @llvm.fmuladd.v8f32(<8 x float>, <8 x float>, <8 x float>)
;masked vectorized load
declare <8 x float> @llvm.masked.load.v8f32.p0(ptr, i32 immarg, <8 x i1>, <8 x float>)
;masked vectorized store
declare void @llvm.masked.store.v8f32.p0(<8 x float>, ptr, i32 immarg, <8 x i1>)
;memset 
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
;Wait what!? you can prefetch on cache? less goo!!!
declare void @llvm.prefetch.p0(ptr, i32 immarg, i32 immarg, i32 immarg)

;libc stuff...
declare ptr @malloc(i64)
declare ptr @aligned_alloc(i64, i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare i64 @atoll(ptr)
declare i32 @pthread_create(ptr, ptr, ptr, ptr)
declare i32 @pthread_join(i64, ptr)

; The matrix format is A[MxK] x B[KxN] -> C[MxN]
; Packing function for B martix to tile (Kb x Nb), 
define void @pack_b(ptr noalias %b_src, ptr noalias %pack_b, i64 %kb, i64 %nb, i64 %N) #0 {
entry: ;enter the function
  br label %j.header

j.header: ; enter j for loop -> for (j = 0; j < Nb ; j += 16)
  %j    = phi i64 [ 0, %entry ],       [ %j.next, %j.latch ]
  %dst  = phi ptr [ %pack_b, %entry ], [ %dst.next, %j.latch ]
  %cond = icmp slt i64 %j, %nb
  br i1 %cond, label %j.check, label %exit

j.check: ;check whether the remaining elements are Nb - j > 16 
  %rem    = sub i64 %nb, %j
  %is_ful = icmp sge i64 %rem, 16
  %src0   = getelementptr inbounds float, ptr %b_src, i64 %j
  br i1 %is_ful, label %full.k.header, label %part.prep

full.k.header: ;enter inner k for-loop -> for (k = 0; k < Kb; k++)
  %k      = phi i64 [ 0, %j.check ],     [ %k.next, %full.k.body ]
  %sp     = phi ptr [ %src0, %j.check ], [ %sp.next, %full.k.body ]
  %dp     = phi ptr [ %dst, %j.check ],  [ %dp.next, %full.k.body ]
  %kcond  = icmp slt i64 %k, %kb
  br i1 %kcond, label %full.k.body, label %j.latch

full.k.body: ; k loop body
  %sp1     = getelementptr inbounds float, ptr %sp, i64 8   ; offset source pointer by 8 and store to sp1
  %v0      = load <8 x float>, ptr %sp,  align 4            ; vectorized loads for 8 float from sp
  %v1      = load <8 x float>, ptr %sp1, align 4            ; vectorized loads for 8 float from sp1
  %dp1     = getelementptr inbounds float, ptr %dp, i64 8   ; offset destination pointer by 8 and store to sp1
  store <8 x float> %v0, ptr %dp,  align 32                 ; store to destination pointer dp
  store <8 x float> %v1, ptr %dp1, align 32                 ; store to destination pointer dp
  %sp.next = getelementptr float, ptr %sp, i64 %N
  %dp.next = getelementptr float, ptr %dp, i64 16
  %k.next  = add i64 %k, 1
  br label %full.k.header

part.prep: ; The Edge cases for values remaining from Nb - j, Mask preparation block
  %rem32  = trunc i64 %rem to i32                                                                    ; truncate to i32
  %ins    = insertelement <8 x i32> poison, i32 %rem32, i32 0                                        ; insert rem32 on 8 array of poison values
  %rvec   = shufflevector <8 x i32> %ins, <8 x i32> poison, <8 x i32> zeroinitializer                ; broadcasts rem32 value to the whole vector
  %m0     = icmp slt <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>, %rvec       ; create a mask with signed less than instruction [0..7]
  %m1     = icmp slt <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>, %rvec ; same for mask 2 for index [8..15]
  %has_hi = icmp sgt i64 %rem, 8
  br label %part.k.header

part.k.header: ; Get all the src and dst pointers
  %pk     = phi i64 [ 0, %part.prep ],     [ %pk.next, %part.k.store ]
  %psp    = phi ptr [ %src0, %part.prep ], [ %psp.next, %part.k.store ]
  %pdp    = phi ptr [ %dst, %part.prep ],  [ %pdp.next, %part.k.store ]
  %pkcond = icmp slt i64 %pk, %kb
  br i1 %pkcond, label %part.k.lo, label %j.latch

part.k.lo: ; lower masked load
  %pv0 = call <8 x float> @llvm.masked.load.v8f32.p0(ptr %psp, i32 4, <8 x i1> %m0, <8 x float> zeroinitializer)
  br i1 %has_hi, label %part.k.hi, label %part.k.store

part.k.hi: ; higher masked load

  %psp1   = getelementptr inbounds float, ptr %psp, i64 8
  %pv1_ld = call <8 x float> @llvm.masked.load.v8f32.p0(ptr %psp1, i32 4, <8 x i1> %m1, <8 x float> zeroinitializer)
  br label %part.k.store

part.k.store: ; zero-padded store
  %pv1      = phi <8 x float> [ zeroinitializer, %part.k.lo ], [ %pv1_ld, %part.k.hi ]
  %pdp1     = getelementptr inbounds float, ptr %pdp, i64 8
  store <8 x float> %pv0, ptr %pdp,  align 32
  store <8 x float> %pv1, ptr %pdp1, align 32
  %psp.next = getelementptr float, ptr %psp, i64 %N
  %pdp.next = getelementptr float, ptr %pdp, i64 16
  %pk.next  = add i64 %pk, 1
  br label %part.k.header

j.latch: ; j increment
  %dst.next = phi ptr [ %dp, %full.k.header ], [ %pdp, %part.k.header ]
  %j.next   = add i64 %j, 16
  br label %j.header

exit: ; TATA, BYE BYE KHATAM
  ret void
}

; Packing function for A matrix to tile (Mb x Kb), 6x8 AVX2 in-lane transpose
define internal void @pack_a(ptr noalias readonly %a_src, ptr noalias writeonly %pack_a, i64 %mb, i64 %kb, i64 %K) #0 {
entry:
  br label %i.header

i.header:
  %i    = phi i64 [ 0, %entry ],       [ %i.next, %i.latch ]
  %dst  = phi ptr [ %pack_a, %entry ], [ %dst.next, %i.latch ]
  %cond = icmp slt i64 %i, %mb
  br i1 %cond, label %i.check, label %exit

i.check:
  %rem    = sub i64 %mb, %i
  %is_ful = icmp sge i64 %rem, 6
  %i_off  = mul i64 %i, %K
  %r0     = getelementptr inbounds float, ptr %a_src, i64 %i_off
  br i1 %is_ful, label %full.prep, label %part.k.header

full.prep:
  %r1  = getelementptr inbounds float, ptr %r0, i64 %K
  %r2  = getelementptr inbounds float, ptr %r1, i64 %K
  %r3  = getelementptr inbounds float, ptr %r2, i64 %K
  %r4  = getelementptr inbounds float, ptr %r3, i64 %K
  %r5  = getelementptr inbounds float, ptr %r4, i64 %K
  %kb8 = and i64 %kb, -8
  br label %full.k8.header

; Main vectorized 6x8 transpose loop: 6 loads, 10 in-lane shuffles, 16 stores per 8 k-steps
full.k8.header:
  %k      = phi i64 [ 0, %full.prep ],    [ %k.next, %full.k8.body ]
  %dp     = phi ptr [ %dst, %full.prep ], [ %dp.next, %full.k8.body ]
  %k8cond = icmp slt i64 %k, %kb8
  br i1 %k8cond, label %full.k8.body, label %full.k1.header

full.k8.body:
  %p0 = getelementptr inbounds float, ptr %r0, i64 %k
  %p1 = getelementptr inbounds float, ptr %r1, i64 %k
  %p2 = getelementptr inbounds float, ptr %r2, i64 %k
  %p3 = getelementptr inbounds float, ptr %r3, i64 %k
  %p4 = getelementptr inbounds float, ptr %r4, i64 %k
  %p5 = getelementptr inbounds float, ptr %r5, i64 %k

  %v0 = load <8 x float>, ptr %p0, align 4
  %v1 = load <8 x float>, ptr %p1, align 4
  %v2 = load <8 x float>, ptr %p2, align 4
  %v3 = load <8 x float>, ptr %p3, align 4
  %v4 = load <8 x float>, ptr %p4, align 4
  %v5 = load <8 x float>, ptr %p5, align 4

  ; Stage 1: in-lane vunpcklps / vunpckhps on row pairs (0,1), (2,3), (4,5)
  %t0 = shufflevector <8 x float> %v0, <8 x float> %v1, <8 x i32> <i32 0, i32 8, i32 1, i32 9, i32 4, i32 12, i32 5, i32 13>
  %t1 = shufflevector <8 x float> %v0, <8 x float> %v1, <8 x i32> <i32 2, i32 10, i32 3, i32 11, i32 6, i32 14, i32 7, i32 15>
  %t2 = shufflevector <8 x float> %v2, <8 x float> %v3, <8 x i32> <i32 0, i32 8, i32 1, i32 9, i32 4, i32 12, i32 5, i32 13>
  %t3 = shufflevector <8 x float> %v2, <8 x float> %v3, <8 x i32> <i32 2, i32 10, i32 3, i32 11, i32 6, i32 14, i32 7, i32 15>
  %t4 = shufflevector <8 x float> %v4, <8 x float> %v5, <8 x i32> <i32 0, i32 8, i32 1, i32 9, i32 4, i32 12, i32 5, i32 13>
  %t5 = shufflevector <8 x float> %v4, <8 x float> %v5, <8 x i32> <i32 2, i32 10, i32 3, i32 11, i32 6, i32 14, i32 7, i32 15>

  ; Stage 2: in-lane vunpcklpd / vunpckhpd to complete 4x4 transposes for rows 0..3
  ; Low 128b lane holds cols 0..3; high 128b lane holds cols 4..7
  %c04 = shufflevector <8 x float> %t0, <8 x float> %t2, <8 x i32> <i32 0, i32 1, i32 8, i32 9, i32 4, i32 5, i32 12, i32 13>
  %c15 = shufflevector <8 x float> %t0, <8 x float> %t2, <8 x i32> <i32 2, i32 3, i32 10, i32 11, i32 6, i32 7, i32 14, i32 15>
  %c26 = shufflevector <8 x float> %t1, <8 x float> %t3, <8 x i32> <i32 0, i32 1, i32 8, i32 9, i32 4, i32 5, i32 12, i32 13>
  %c37 = shufflevector <8 x float> %t1, <8 x float> %t3, <8 x i32> <i32 2, i32 3, i32 10, i32 11, i32 6, i32 7, i32 14, i32 15>

  ; Split rows 4..5 once into 128-bit halves (low = cols 0..3, high = cols 4..7)
  %t4_lo = shufflevector <8 x float> %t4, <8 x float> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %t4_hi = shufflevector <8 x float> %t4, <8 x float> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %t5_lo = shufflevector <8 x float> %t5, <8 x float> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %t5_hi = shufflevector <8 x float> %t5, <8 x float> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>

  ; Extract 8 transposed columns (rows 0..3 as <4 x float>, rows 4..5 as <2 x float>)
  %c0_lo = shufflevector <8 x float> %c04, <8 x float> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %c4_lo = shufflevector <8 x float> %c04, <8 x float> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %c1_lo = shufflevector <8 x float> %c15, <8 x float> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %c5_lo = shufflevector <8 x float> %c15, <8 x float> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %c2_lo = shufflevector <8 x float> %c26, <8 x float> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %c6_lo = shufflevector <8 x float> %c26, <8 x float> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %c3_lo = shufflevector <8 x float> %c37, <8 x float> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %c7_lo = shufflevector <8 x float> %c37, <8 x float> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>

  %c0_hi = shufflevector <4 x float> %t4_lo, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %c1_hi = shufflevector <4 x float> %t4_lo, <4 x float> poison, <2 x i32> <i32 2, i32 3>
  %c2_hi = shufflevector <4 x float> %t5_lo, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %c3_hi = shufflevector <4 x float> %t5_lo, <4 x float> poison, <2 x i32> <i32 2, i32 3>
  %c4_hi = shufflevector <4 x float> %t4_hi, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %c5_hi = shufflevector <4 x float> %t4_hi, <4 x float> poison, <2 x i32> <i32 2, i32 3>
  %c6_hi = shufflevector <4 x float> %t5_hi, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %c7_hi = shufflevector <4 x float> %t5_hi, <4 x float> poison, <2 x i32> <i32 2, i32 3>

  ; Store 48 floats (192 bytes) sequentially
  %d4  = getelementptr inbounds float, ptr %dp, i64 4
  %d6  = getelementptr inbounds float, ptr %dp, i64 6
  %d10 = getelementptr inbounds float, ptr %dp, i64 10
  %d12 = getelementptr inbounds float, ptr %dp, i64 12
  %d16 = getelementptr inbounds float, ptr %dp, i64 16
  %d18 = getelementptr inbounds float, ptr %dp, i64 18
  %d22 = getelementptr inbounds float, ptr %dp, i64 22
  %d24 = getelementptr inbounds float, ptr %dp, i64 24
  %d28 = getelementptr inbounds float, ptr %dp, i64 28
  %d30 = getelementptr inbounds float, ptr %dp, i64 30
  %d34 = getelementptr inbounds float, ptr %dp, i64 34
  %d36 = getelementptr inbounds float, ptr %dp, i64 36
  %d40 = getelementptr inbounds float, ptr %dp, i64 40
  %d42 = getelementptr inbounds float, ptr %dp, i64 42
  %d46 = getelementptr inbounds float, ptr %dp, i64 46

  store <4 x float> %c0_lo, ptr %dp,  align 4
  store <2 x float> %c0_hi, ptr %d4,  align 4
  store <4 x float> %c1_lo, ptr %d6,  align 4
  store <2 x float> %c1_hi, ptr %d10, align 4
  store <4 x float> %c2_lo, ptr %d12, align 4
  store <2 x float> %c2_hi, ptr %d16, align 4
  store <4 x float> %c3_lo, ptr %d18, align 4
  store <2 x float> %c3_hi, ptr %d22, align 4
  store <4 x float> %c4_lo, ptr %d24, align 4
  store <2 x float> %c4_hi, ptr %d28, align 4
  store <4 x float> %c5_lo, ptr %d30, align 4
  store <2 x float> %c5_hi, ptr %d34, align 4
  store <4 x float> %c6_lo, ptr %d36, align 4
  store <2 x float> %c6_hi, ptr %d40, align 4
  store <4 x float> %c7_lo, ptr %d42, align 4
  store <2 x float> %c7_hi, ptr %d46, align 4

  %dp.next = getelementptr float, ptr %dp, i64 48
  %k.next  = add i64 %k, 8
  br label %full.k8.header, !llvm.loop !0

; Scalar remainder loop (0..7 leftover k-steps)
full.k1.header:
  %k1     = phi i64 [ %k, %full.k8.header ],  [ %k1.next, %full.k1.body ]
  %dp1    = phi ptr [ %dp, %full.k8.header ], [ %dp1.next, %full.k1.body ]
  %k1cond = icmp slt i64 %k1, %kb
  br i1 %k1cond, label %full.k1.body, label %i.latch

full.k1.body:
  %s0  = getelementptr inbounds float, ptr %r0, i64 %k1
  %s1  = getelementptr inbounds float, ptr %r1, i64 %k1
  %s2  = getelementptr inbounds float, ptr %r2, i64 %k1
  %s3  = getelementptr inbounds float, ptr %r3, i64 %k1
  %s4  = getelementptr inbounds float, ptr %r4, i64 %k1
  %s5  = getelementptr inbounds float, ptr %r5, i64 %k1

  %sv0 = load float, ptr %s0, align 4
  %sv1 = load float, ptr %s1, align 4
  %sv2 = load float, ptr %s2, align 4
  %sv3 = load float, ptr %s3, align 4
  %sv4 = load float, ptr %s4, align 4
  %sv5 = load float, ptr %s5, align 4

  %sd1 = getelementptr inbounds float, ptr %dp1, i64 1
  %sd2 = getelementptr inbounds float, ptr %dp1, i64 2
  %sd3 = getelementptr inbounds float, ptr %dp1, i64 3
  %sd4 = getelementptr inbounds float, ptr %dp1, i64 4
  %sd5 = getelementptr inbounds float, ptr %dp1, i64 5

  store float %sv0, ptr %dp1, align 4
  store float %sv1, ptr %sd1, align 4
  store float %sv2, ptr %sd2, align 4
  store float %sv3, ptr %sd3, align 4
  store float %sv4, ptr %sd4, align 4
  store float %sv5, ptr %sd5, align 4

  %dp1.next = getelementptr float, ptr %dp1, i64 6
  %k1.next  = add i64 %k1, 1
  br label %full.k1.header, !llvm.loop !2

; Partial M-tail (1..5 rows, zero-padded to 6)
part.k.header:
  %pk     = phi i64 [ 0, %i.check ],    [ %pk.next, %part.k.latch ]
  %pdp    = phi ptr [ %dst, %i.check ], [ %pdp.next, %part.k.latch ]
  %pkcond = icmp slt i64 %pk, %kb
  br i1 %pkcond, label %part.r.header, label %i.latch

part.r.header:
  %r     = phi i64 [ 0, %part.k.header ], [ %r.next, %part.r.store ]
  %rcond = icmp slt i64 %r, 6
  br i1 %rcond, label %part.r.check, label %part.k.latch

part.r.check:
  %in_row = icmp slt i64 %r, %rem
  br i1 %in_row, label %part.r.load, label %part.r.store

part.r.load:
  %rk    = mul i64 %r, %K
  %r_off = add i64 %rk, %pk
  %rp    = getelementptr inbounds float, ptr %r0, i64 %r_off
  %rval  = load float, ptr %rp, align 4
  br label %part.r.store

part.r.store:
  %val    = phi float [ 0.0, %part.r.check ], [ %rval, %part.r.load ]
  %pd     = getelementptr inbounds float, ptr %pdp, i64 %r
  store float %val, ptr %pd, align 4
  %r.next = add i64 %r, 1
  br label %part.r.header

part.k.latch:
  %pdp.next = getelementptr float, ptr %pdp, i64 6
  %pk.next  = add i64 %pk, 1
  br label %part.k.header

i.latch:
  %dst.next = phi ptr [ %dp1, %full.k1.header ], [ %pdp, %part.k.header ]
  %i.next   = add i64 %i, 6
  br label %i.header

exit:
  ret void
}

define internal void @ukernel_6x16(ptr noalias %a_panel, ptr noalias %b_panel, ptr noalias %c_ptr, i64 %kb, i64 %N, i1 %do_pf) #0 {
entry:
  %c_p1   = getelementptr inbounds float, ptr %c_ptr, i64 %N
  %c_p2   = getelementptr inbounds float, ptr %c_p1,  i64 %N
  %c_p3   = getelementptr inbounds float, ptr %c_p2,  i64 %N
  %c_p4   = getelementptr inbounds float, ptr %c_p3,  i64 %N
  %c_p5   = getelementptr inbounds float, ptr %c_p4,  i64 %N

  %c_p0_1 = getelementptr inbounds float, ptr %c_ptr, i64 8
  %c_p1_1 = getelementptr inbounds float, ptr %c_p1,  i64 8
  %c_p2_1 = getelementptr inbounds float, ptr %c_p2,  i64 8
  %c_p3_1 = getelementptr inbounds float, ptr %c_p3,  i64 8
  %c_p4_1 = getelementptr inbounds float, ptr %c_p4,  i64 8
  %c_p5_1 = getelementptr inbounds float, ptr %c_p5,  i64 8

  %c00_init = load <8 x float>, ptr %c_ptr,  align 4
  %c01_init = load <8 x float>, ptr %c_p0_1, align 4
  %c10_init = load <8 x float>, ptr %c_p1,   align 4
  %c11_init = load <8 x float>, ptr %c_p1_1, align 4
  %c20_init = load <8 x float>, ptr %c_p2,   align 4
  %c21_init = load <8 x float>, ptr %c_p2_1, align 4
  %c30_init = load <8 x float>, ptr %c_p3,   align 4
  %c31_init = load <8 x float>, ptr %c_p3_1, align 4
  %c40_init = load <8 x float>, ptr %c_p4,   align 4
  %c41_init = load <8 x float>, ptr %c_p4_1, align 4
  %c50_init = load <8 x float>, ptr %c_p5,   align 4
  %c51_init = load <8 x float>, ptr %c_p5_1, align 4

  br i1 %do_pf, label %pf_next_c, label %kloop4.prep

; Prefetch the 6 rows of the NEXT ir tile (i+6 .. i+11) while this kloop runs
pf_next_c:
  %pf0 = getelementptr float, ptr %c_p5, i64 %N
  %pf1 = getelementptr float, ptr %pf0,  i64 %N
  %pf2 = getelementptr float, ptr %pf1,  i64 %N
  %pf3 = getelementptr float, ptr %pf2,  i64 %N
  %pf4 = getelementptr float, ptr %pf3,  i64 %N
  %pf5 = getelementptr float, ptr %pf4,  i64 %N
  call void @llvm.prefetch.p0(ptr %pf0, i32 1, i32 3, i32 1)
  call void @llvm.prefetch.p0(ptr %pf1, i32 1, i32 3, i32 1)
  call void @llvm.prefetch.p0(ptr %pf2, i32 1, i32 3, i32 1)
  call void @llvm.prefetch.p0(ptr %pf3, i32 1, i32 3, i32 1)
  call void @llvm.prefetch.p0(ptr %pf4, i32 1, i32 3, i32 1)
  call void @llvm.prefetch.p0(ptr %pf5, i32 1, i32 3, i32 1)
  br label %kloop4.prep

kloop4.prep:
  %kb4 = and i64 %kb, -4
  br label %kloop4.header

;  4x Manually Unrolled K Loop 
kloop4.header:
  %k     = phi i64         [ 0,         %kloop4.prep ], [ %k.next,     %kloop4.body ]
  %a_ptr = phi ptr         [ %a_panel,  %kloop4.prep ], [ %a_ptr.next, %kloop4.body ]
  %b_ptr = phi ptr         [ %b_panel,  %kloop4.prep ], [ %b_ptr.next, %kloop4.body ]
  %c00   = phi <8 x float> [ %c00_init, %kloop4.prep ], [ %u3_c00,     %kloop4.body ]
  %c01   = phi <8 x float> [ %c01_init, %kloop4.prep ], [ %u3_c01,     %kloop4.body ]
  %c10   = phi <8 x float> [ %c10_init, %kloop4.prep ], [ %u3_c10,     %kloop4.body ]
  %c11   = phi <8 x float> [ %c11_init, %kloop4.prep ], [ %u3_c11,     %kloop4.body ]
  %c20   = phi <8 x float> [ %c20_init, %kloop4.prep ], [ %u3_c20,     %kloop4.body ]
  %c21   = phi <8 x float> [ %c21_init, %kloop4.prep ], [ %u3_c21,     %kloop4.body ]
  %c30   = phi <8 x float> [ %c30_init, %kloop4.prep ], [ %u3_c30,     %kloop4.body ]
  %c31   = phi <8 x float> [ %c31_init, %kloop4.prep ], [ %u3_c31,     %kloop4.body ]
  %c40   = phi <8 x float> [ %c40_init, %kloop4.prep ], [ %u3_c40,     %kloop4.body ]
  %c41   = phi <8 x float> [ %c41_init, %kloop4.prep ], [ %u3_c41,     %kloop4.body ]
  %c50   = phi <8 x float> [ %c50_init, %kloop4.prep ], [ %u3_c50,     %kloop4.body ]
  %c51   = phi <8 x float> [ %c51_init, %kloop4.prep ], [ %u3_c51,     %kloop4.body ]

  %k4cond = icmp slt i64 %k, %kb4
  br i1 %k4cond, label %kloop4.body, label %kloop1.header

kloop4.body:
  ; Optional L1 prefetch for packA (256 B ahead; non-inbounds so safe near end)
  %a_pf = getelementptr float, ptr %a_ptr, i64 64
  call void @llvm.prefetch.p0(ptr %a_pf, i32 0, i32 3, i32 1)

  ;  Unroll step 0 (b + 0..15, a + 0..5) 
  %u0_b1p = getelementptr inbounds float, ptr %b_ptr, i64 8
  %u0_b0  = load <8 x float>, ptr %b_ptr,  align 32
  %u0_b1  = load <8 x float>, ptr %u0_b1p, align 32

  %u0_a0s = load float, ptr %a_ptr, align 4
  %u0_a0i = insertelement <8 x float> poison, float %u0_a0s, i32 0
  %u0_a0  = shufflevector <8 x float> %u0_a0i, <8 x float> poison, <8 x i32> zeroinitializer
  %u0_c00 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u0_a0, <8 x float> %u0_b0, <8 x float> %c00)
  %u0_c01 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u0_a0, <8 x float> %u0_b1, <8 x float> %c01)

  %u0_p1  = getelementptr inbounds float, ptr %a_ptr, i64 1
  %u0_a1s = load float, ptr %u0_p1, align 4
  %u0_a1i = insertelement <8 x float> poison, float %u0_a1s, i32 0
  %u0_a1  = shufflevector <8 x float> %u0_a1i, <8 x float> poison, <8 x i32> zeroinitializer
  %u0_c10 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u0_a1, <8 x float> %u0_b0, <8 x float> %c10)
  %u0_c11 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u0_a1, <8 x float> %u0_b1, <8 x float> %c11)

  %u0_p2  = getelementptr inbounds float, ptr %a_ptr, i64 2
  %u0_a2s = load float, ptr %u0_p2, align 4
  %u0_a2i = insertelement <8 x float> poison, float %u0_a2s, i32 0
  %u0_a2  = shufflevector <8 x float> %u0_a2i, <8 x float> poison, <8 x i32> zeroinitializer
  %u0_c20 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u0_a2, <8 x float> %u0_b0, <8 x float> %c20)
  %u0_c21 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u0_a2, <8 x float> %u0_b1, <8 x float> %c21)

  %u0_p3  = getelementptr inbounds float, ptr %a_ptr, i64 3
  %u0_a3s = load float, ptr %u0_p3, align 4
  %u0_a3i = insertelement <8 x float> poison, float %u0_a3s, i32 0
  %u0_a3  = shufflevector <8 x float> %u0_a3i, <8 x float> poison, <8 x i32> zeroinitializer
  %u0_c30 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u0_a3, <8 x float> %u0_b0, <8 x float> %c30)
  %u0_c31 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u0_a3, <8 x float> %u0_b1, <8 x float> %c31)

  %u0_p4  = getelementptr inbounds float, ptr %a_ptr, i64 4
  %u0_a4s = load float, ptr %u0_p4, align 4
  %u0_a4i = insertelement <8 x float> poison, float %u0_a4s, i32 0
  %u0_a4  = shufflevector <8 x float> %u0_a4i, <8 x float> poison, <8 x i32> zeroinitializer
  %u0_c40 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u0_a4, <8 x float> %u0_b0, <8 x float> %c40)
  %u0_c41 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u0_a4, <8 x float> %u0_b1, <8 x float> %c41)

  %u0_p5  = getelementptr inbounds float, ptr %a_ptr, i64 5
  %u0_a5s = load float, ptr %u0_p5, align 4
  %u0_a5i = insertelement <8 x float> poison, float %u0_a5s, i32 0
  %u0_a5  = shufflevector <8 x float> %u0_a5i, <8 x float> poison, <8 x i32> zeroinitializer
  %u0_c50 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u0_a5, <8 x float> %u0_b0, <8 x float> %c50)
  %u0_c51 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u0_a5, <8 x float> %u0_b1, <8 x float> %c51)

  ;  Unroll step 1 (b + 16..31, a + 6..11) 
  %u1_b0p = getelementptr inbounds float, ptr %b_ptr, i64 16
  %u1_b1p = getelementptr inbounds float, ptr %b_ptr, i64 24
  %u1_b0  = load <8 x float>, ptr %u1_b0p, align 32
  %u1_b1  = load <8 x float>, ptr %u1_b1p, align 32

  %u1_p0  = getelementptr inbounds float, ptr %a_ptr, i64 6
  %u1_a0s = load float, ptr %u1_p0, align 4
  %u1_a0i = insertelement <8 x float> poison, float %u1_a0s, i32 0
  %u1_a0  = shufflevector <8 x float> %u1_a0i, <8 x float> poison, <8 x i32> zeroinitializer
  %u1_c00 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u1_a0, <8 x float> %u1_b0, <8 x float> %u0_c00)
  %u1_c01 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u1_a0, <8 x float> %u1_b1, <8 x float> %u0_c01)

  %u1_p1  = getelementptr inbounds float, ptr %a_ptr, i64 7
  %u1_a1s = load float, ptr %u1_p1, align 4
  %u1_a1i = insertelement <8 x float> poison, float %u1_a1s, i32 0
  %u1_a1  = shufflevector <8 x float> %u1_a1i, <8 x float> poison, <8 x i32> zeroinitializer
  %u1_c10 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u1_a1, <8 x float> %u1_b0, <8 x float> %u0_c10)
  %u1_c11 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u1_a1, <8 x float> %u1_b1, <8 x float> %u0_c11)

  %u1_p2  = getelementptr inbounds float, ptr %a_ptr, i64 8
  %u1_a2s = load float, ptr %u1_p2, align 4
  %u1_a2i = insertelement <8 x float> poison, float %u1_a2s, i32 0
  %u1_a2  = shufflevector <8 x float> %u1_a2i, <8 x float> poison, <8 x i32> zeroinitializer
  %u1_c20 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u1_a2, <8 x float> %u1_b0, <8 x float> %u0_c20)
  %u1_c21 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u1_a2, <8 x float> %u1_b1, <8 x float> %u0_c21)

  %u1_p3  = getelementptr inbounds float, ptr %a_ptr, i64 9
  %u1_a3s = load float, ptr %u1_p3, align 4
  %u1_a3i = insertelement <8 x float> poison, float %u1_a3s, i32 0
  %u1_a3  = shufflevector <8 x float> %u1_a3i, <8 x float> poison, <8 x i32> zeroinitializer
  %u1_c30 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u1_a3, <8 x float> %u1_b0, <8 x float> %u0_c30)
  %u1_c31 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u1_a3, <8 x float> %u1_b1, <8 x float> %u0_c31)

  %u1_p4  = getelementptr inbounds float, ptr %a_ptr, i64 10
  %u1_a4s = load float, ptr %u1_p4, align 4
  %u1_a4i = insertelement <8 x float> poison, float %u1_a4s, i32 0
  %u1_a4  = shufflevector <8 x float> %u1_a4i, <8 x float> poison, <8 x i32> zeroinitializer
  %u1_c40 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u1_a4, <8 x float> %u1_b0, <8 x float> %u0_c40)
  %u1_c41 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u1_a4, <8 x float> %u1_b1, <8 x float> %u0_c41)

  %u1_p5  = getelementptr inbounds float, ptr %a_ptr, i64 11
  %u1_a5s = load float, ptr %u1_p5, align 4
  %u1_a5i = insertelement <8 x float> poison, float %u1_a5s, i32 0
  %u1_a5  = shufflevector <8 x float> %u1_a5i, <8 x float> poison, <8 x i32> zeroinitializer
  %u1_c50 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u1_a5, <8 x float> %u1_b0, <8 x float> %u0_c50)
  %u1_c51 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u1_a5, <8 x float> %u1_b1, <8 x float> %u0_c51)

  ;  Unroll step 2 (b + 32..47, a + 12..17) 
  %u2_b0p = getelementptr inbounds float, ptr %b_ptr, i64 32
  %u2_b1p = getelementptr inbounds float, ptr %b_ptr, i64 40
  %u2_b0  = load <8 x float>, ptr %u2_b0p, align 32
  %u2_b1  = load <8 x float>, ptr %u2_b1p, align 32

  %u2_p0  = getelementptr inbounds float, ptr %a_ptr, i64 12
  %u2_a0s = load float, ptr %u2_p0, align 4
  %u2_a0i = insertelement <8 x float> poison, float %u2_a0s, i32 0
  %u2_a0  = shufflevector <8 x float> %u2_a0i, <8 x float> poison, <8 x i32> zeroinitializer
  %u2_c00 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u2_a0, <8 x float> %u2_b0, <8 x float> %u1_c00)
  %u2_c01 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u2_a0, <8 x float> %u2_b1, <8 x float> %u1_c01)

  %u2_p1  = getelementptr inbounds float, ptr %a_ptr, i64 13
  %u2_a1s = load float, ptr %u2_p1, align 4
  %u2_a1i = insertelement <8 x float> poison, float %u2_a1s, i32 0
  %u2_a1  = shufflevector <8 x float> %u2_a1i, <8 x float> poison, <8 x i32> zeroinitializer
  %u2_c10 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u2_a1, <8 x float> %u2_b0, <8 x float> %u1_c10)
  %u2_c11 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u2_a1, <8 x float> %u2_b1, <8 x float> %u1_c11)

  %u2_p2  = getelementptr inbounds float, ptr %a_ptr, i64 14
  %u2_a2s = load float, ptr %u2_p2, align 4
  %u2_a2i = insertelement <8 x float> poison, float %u2_a2s, i32 0
  %u2_a2  = shufflevector <8 x float> %u2_a2i, <8 x float> poison, <8 x i32> zeroinitializer
  %u2_c20 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u2_a2, <8 x float> %u2_b0, <8 x float> %u1_c20)
  %u2_c21 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u2_a2, <8 x float> %u2_b1, <8 x float> %u1_c21)

  %u2_p3  = getelementptr inbounds float, ptr %a_ptr, i64 15
  %u2_a3s = load float, ptr %u2_p3, align 4
  %u2_a3i = insertelement <8 x float> poison, float %u2_a3s, i32 0
  %u2_a3  = shufflevector <8 x float> %u2_a3i, <8 x float> poison, <8 x i32> zeroinitializer
  %u2_c30 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u2_a3, <8 x float> %u2_b0, <8 x float> %u1_c30)
  %u2_c31 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u2_a3, <8 x float> %u2_b1, <8 x float> %u1_c31)

  %u2_p4  = getelementptr inbounds float, ptr %a_ptr, i64 16
  %u2_a4s = load float, ptr %u2_p4, align 4
  %u2_a4i = insertelement <8 x float> poison, float %u2_a4s, i32 0
  %u2_a4  = shufflevector <8 x float> %u2_a4i, <8 x float> poison, <8 x i32> zeroinitializer
  %u2_c40 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u2_a4, <8 x float> %u2_b0, <8 x float> %u1_c40)
  %u2_c41 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u2_a4, <8 x float> %u2_b1, <8 x float> %u1_c41)

  %u2_p5  = getelementptr inbounds float, ptr %a_ptr, i64 17
  %u2_a5s = load float, ptr %u2_p5, align 4
  %u2_a5i = insertelement <8 x float> poison, float %u2_a5s, i32 0
  %u2_a5  = shufflevector <8 x float> %u2_a5i, <8 x float> poison, <8 x i32> zeroinitializer
  %u2_c50 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u2_a5, <8 x float> %u2_b0, <8 x float> %u1_c50)
  %u2_c51 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u2_a5, <8 x float> %u2_b1, <8 x float> %u1_c51)

  ;  Unroll step 3 (b + 48..63, a + 18..23) 
  %u3_b0p = getelementptr inbounds float, ptr %b_ptr, i64 48
  %u3_b1p = getelementptr inbounds float, ptr %b_ptr, i64 56
  %u3_b0  = load <8 x float>, ptr %u3_b0p, align 32
  %u3_b1  = load <8 x float>, ptr %u3_b1p, align 32

  %u3_p0  = getelementptr inbounds float, ptr %a_ptr, i64 18
  %u3_a0s = load float, ptr %u3_p0, align 4
  %u3_a0i = insertelement <8 x float> poison, float %u3_a0s, i32 0
  %u3_a0  = shufflevector <8 x float> %u3_a0i, <8 x float> poison, <8 x i32> zeroinitializer
  %u3_c00 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u3_a0, <8 x float> %u3_b0, <8 x float> %u2_c00)
  %u3_c01 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u3_a0, <8 x float> %u3_b1, <8 x float> %u2_c01)

  %u3_p1  = getelementptr inbounds float, ptr %a_ptr, i64 19
  %u3_a1s = load float, ptr %u3_p1, align 4
  %u3_a1i = insertelement <8 x float> poison, float %u3_a1s, i32 0
  %u3_a1  = shufflevector <8 x float> %u3_a1i, <8 x float> poison, <8 x i32> zeroinitializer
  %u3_c10 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u3_a1, <8 x float> %u3_b0, <8 x float> %u2_c10)
  %u3_c11 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u3_a1, <8 x float> %u3_b1, <8 x float> %u2_c11)

  %u3_p2  = getelementptr inbounds float, ptr %a_ptr, i64 20
  %u3_a2s = load float, ptr %u3_p2, align 4
  %u3_a2i = insertelement <8 x float> poison, float %u3_a2s, i32 0
  %u3_a2  = shufflevector <8 x float> %u3_a2i, <8 x float> poison, <8 x i32> zeroinitializer
  %u3_c20 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u3_a2, <8 x float> %u3_b0, <8 x float> %u2_c20)
  %u3_c21 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u3_a2, <8 x float> %u3_b1, <8 x float> %u2_c21)

  %u3_p3  = getelementptr inbounds float, ptr %a_ptr, i64 21
  %u3_a3s = load float, ptr %u3_p3, align 4
  %u3_a3i = insertelement <8 x float> poison, float %u3_a3s, i32 0
  %u3_a3  = shufflevector <8 x float> %u3_a3i, <8 x float> poison, <8 x i32> zeroinitializer
  %u3_c30 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u3_a3, <8 x float> %u3_b0, <8 x float> %u2_c30)
  %u3_c31 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u3_a3, <8 x float> %u3_b1, <8 x float> %u2_c31)

  %u3_p4  = getelementptr inbounds float, ptr %a_ptr, i64 22
  %u3_a4s = load float, ptr %u3_p4, align 4
  %u3_a4i = insertelement <8 x float> poison, float %u3_a4s, i32 0
  %u3_a4  = shufflevector <8 x float> %u3_a4i, <8 x float> poison, <8 x i32> zeroinitializer
  %u3_c40 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u3_a4, <8 x float> %u3_b0, <8 x float> %u2_c40)
  %u3_c41 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u3_a4, <8 x float> %u3_b1, <8 x float> %u2_c41)

  %u3_p5  = getelementptr inbounds float, ptr %a_ptr, i64 23
  %u3_a5s = load float, ptr %u3_p5, align 4
  %u3_a5i = insertelement <8 x float> poison, float %u3_a5s, i32 0
  %u3_a5  = shufflevector <8 x float> %u3_a5i, <8 x float> poison, <8 x i32> zeroinitializer
  %u3_c50 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u3_a5, <8 x float> %u3_b0, <8 x float> %u2_c50)
  %u3_c51 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %u3_a5, <8 x float> %u3_b1, <8 x float> %u2_c51)

  %a_ptr.next = getelementptr float, ptr %a_ptr, i64 24
  %b_ptr.next = getelementptr float, ptr %b_ptr, i64 64
  %k.next     = add i64 %k, 4
  br label %kloop4.header

;  Remainder K Loop (0..3 leftover steps when kb % 4 != 0) 
kloop1.header:
  %k1     = phi i64         [ %k,     %kloop4.header ], [ %k1.next,     %kloop1.body ]
  %a_ptr1 = phi ptr         [ %a_ptr, %kloop4.header ], [ %a_ptr1.next, %kloop1.body ]
  %b_ptr1 = phi ptr         [ %b_ptr, %kloop4.header ], [ %b_ptr1.next, %kloop1.body ]
  %r00    = phi <8 x float> [ %c00,   %kloop4.header ], [ %r00_next,    %kloop1.body ]
  %r01    = phi <8 x float> [ %c01,   %kloop4.header ], [ %r01_next,    %kloop1.body ]
  %r10    = phi <8 x float> [ %c10,   %kloop4.header ], [ %r10_next,    %kloop1.body ]
  %r11    = phi <8 x float> [ %c11,   %kloop4.header ], [ %r11_next,    %kloop1.body ]
  %r20    = phi <8 x float> [ %c20,   %kloop4.header ], [ %r20_next,    %kloop1.body ]
  %r21    = phi <8 x float> [ %c21,   %kloop4.header ], [ %r21_next,    %kloop1.body ]
  %r30    = phi <8 x float> [ %c30,   %kloop4.header ], [ %r30_next,    %kloop1.body ]
  %r31    = phi <8 x float> [ %c31,   %kloop4.header ], [ %r31_next,    %kloop1.body ]
  %r40    = phi <8 x float> [ %c40,   %kloop4.header ], [ %r40_next,    %kloop1.body ]
  %r41    = phi <8 x float> [ %c41,   %kloop4.header ], [ %r41_next,    %kloop1.body ]
  %r50    = phi <8 x float> [ %c50,   %kloop4.header ], [ %r50_next,    %kloop1.body ]
  %r51    = phi <8 x float> [ %c51,   %kloop4.header ], [ %r51_next,    %kloop1.body ]

  %k1cond = icmp slt i64 %k1, %kb
  br i1 %k1cond, label %kloop1.body, label %kloop.exit

kloop1.body:
  %rb1p     = getelementptr inbounds float, ptr %b_ptr1, i64 8
  %rb0      = load <8 x float>, ptr %b_ptr1, align 32
  %rb1      = load <8 x float>, ptr %rb1p,   align 32

  %ra0s     = load float, ptr %a_ptr1, align 4
  %ra0i     = insertelement <8 x float> poison, float %ra0s, i32 0
  %ra0      = shufflevector <8 x float> %ra0i, <8 x float> poison, <8 x i32> zeroinitializer
  %r00_next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ra0, <8 x float> %rb0, <8 x float> %r00)
  %r01_next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ra0, <8 x float> %rb1, <8 x float> %r01)

  %rp1      = getelementptr inbounds float, ptr %a_ptr1, i64 1
  %ra1s     = load float, ptr %rp1, align 4
  %ra1i     = insertelement <8 x float> poison, float %ra1s, i32 0
  %ra1      = shufflevector <8 x float> %ra1i, <8 x float> poison, <8 x i32> zeroinitializer
  %r10_next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ra1, <8 x float> %rb0, <8 x float> %r10)
  %r11_next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ra1, <8 x float> %rb1, <8 x float> %r11)

  %rp2      = getelementptr inbounds float, ptr %a_ptr1, i64 2
  %ra2s     = load float, ptr %rp2, align 4
  %ra2i     = insertelement <8 x float> poison, float %ra2s, i32 0
  %ra2      = shufflevector <8 x float> %ra2i, <8 x float> poison, <8 x i32> zeroinitializer
  %r20_next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ra2, <8 x float> %rb0, <8 x float> %r20)
  %r21_next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ra2, <8 x float> %rb1, <8 x float> %r21)

  %rp3      = getelementptr inbounds float, ptr %a_ptr1, i64 3
  %ra3s     = load float, ptr %rp3, align 4
  %ra3i     = insertelement <8 x float> poison, float %ra3s, i32 0
  %ra3      = shufflevector <8 x float> %ra3i, <8 x float> poison, <8 x i32> zeroinitializer
  %r30_next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ra3, <8 x float> %rb0, <8 x float> %r30)
  %r31_next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ra3, <8 x float> %rb1, <8 x float> %r31)

  %rp4      = getelementptr inbounds float, ptr %a_ptr1, i64 4
  %ra4s     = load float, ptr %rp4, align 4
  %ra4i     = insertelement <8 x float> poison, float %ra4s, i32 0
  %ra4      = shufflevector <8 x float> %ra4i, <8 x float> poison, <8 x i32> zeroinitializer
  %r40_next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ra4, <8 x float> %rb0, <8 x float> %r40)
  %r41_next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ra4, <8 x float> %rb1, <8 x float> %r41)

  %rp5      = getelementptr inbounds float, ptr %a_ptr1, i64 5
  %ra5s     = load float, ptr %rp5, align 4
  %ra5i     = insertelement <8 x float> poison, float %ra5s, i32 0
  %ra5      = shufflevector <8 x float> %ra5i, <8 x float> poison, <8 x i32> zeroinitializer
  %r50_next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ra5, <8 x float> %rb0, <8 x float> %r50)
  %r51_next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ra5, <8 x float> %rb1, <8 x float> %r51)

  %a_ptr1.next = getelementptr float, ptr %a_ptr1, i64 6
  %b_ptr1.next = getelementptr float, ptr %b_ptr1, i64 16
  %k1.next     = add i64 %k1, 1
  br label %kloop1.header

kloop.exit:
  store <8 x float> %r00, ptr %c_ptr,  align 4
  store <8 x float> %r01, ptr %c_p0_1, align 4
  store <8 x float> %r10, ptr %c_p1,   align 4
  store <8 x float> %r11, ptr %c_p1_1, align 4
  store <8 x float> %r20, ptr %c_p2,   align 4
  store <8 x float> %r21, ptr %c_p2_1, align 4
  store <8 x float> %r30, ptr %c_p3,   align 4
  store <8 x float> %r31, ptr %c_p3_1, align 4
  store <8 x float> %r40, ptr %c_p4,   align 4
  store <8 x float> %r41, ptr %c_p4_1, align 4
  store <8 x float> %r50, ptr %c_p5,   align 4
  store <8 x float> %r51, ptr %c_p5_1, align 4
  ret void
}

define void @gemm(ptr noalias %a, ptr noalias %b, ptr noalias %c, i64 %M, i64 %N, i64 %K, i64 %Nc, i64 %Mc, i64 %Kc) #0 {
entry:
  %m_pos  = icmp sgt i64 %M, 0
  %n_pos  = icmp sgt i64 %N, 0
  %k_pos  = icmp sgt i64 %K, 0
  %nc_pos = icmp sgt i64 %Nc, 0
  %mc_pos = icmp sgt i64 %Mc, 0
  %kc_pos = icmp sgt i64 %Kc, 0
  %nc_rem = srem i64 %Nc, 16
  %nc_m16 = icmp eq i64 %nc_rem, 0
  %mc_rem = srem i64 %Mc, 6
  %mc_m6  = icmp eq i64 %mc_rem, 0
  %ok1    = and i1 %m_pos, %n_pos
  %ok2    = and i1 %ok1, %k_pos
  %ok3    = and i1 %ok2, %nc_pos
  %ok4    = and i1 %ok3, %mc_pos
  %ok5    = and i1 %ok4, %kc_pos
  %ok6    = and i1 %ok5, %nc_m16
  %all_ok = and i1 %ok6, %mc_m6
  br i1 %all_ok, label %precompute, label %exit

precompute:
  %remM = srem i64 %M, 6
  %M6   = sub i64 %M, %remM
  %remN = srem i64 %N, 16
  %N16  = sub i64 %N, %remN

  %remN32  = trunc i64 %remN to i32
  %rem_ins = insertelement <8 x i32> poison, i32 %remN32, i32 0
  %rem_vec = shufflevector <8 x i32> %rem_ins, <8 x i32> poison, <8 x i32> zeroinitializer
  %mask0   = icmp slt <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>, %rem_vec
  %mask1   = icmp slt <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>, %rem_vec

  %has_remN_hi = icmp sgt i64 %remN, 8

  %pb_elems = mul i64 %Kc, %Nc
  %pb_bytes = shl i64 %pb_elems, 2
  %pb_pad   = add i64 %pb_bytes, 31
  %pb_alloc = and i64 %pb_pad, -32
  %packB    = call ptr @aligned_alloc(i64 32, i64 %pb_alloc)

  %pa_elems = mul i64 %Mc, %Kc
  %pa_bytes = shl i64 %pa_elems, 2
  %pa_pad   = add i64 %pa_bytes, 31
  %pa_alloc = and i64 %pa_pad, -32
  %packA    = call ptr @aligned_alloc(i64 32, i64 %pa_alloc)
  br label %jc.header

jc.header:
  %jc      = phi i64 [ 0, %precompute ], [ %j_end, %jc.latch ]
  %jc_cond = icmp slt i64 %jc, %N
  br i1 %jc_cond, label %jc.prep, label %cleanup

jc.prep:
  %n_rem    = sub i64 %N, %jc
  %n_lt     = icmp slt i64 %n_rem, %Nc
  %nb       = select i1 %n_lt, i64 %n_rem, i64 %Nc
  %j_end    = add i64 %jc, %nb
  %jr_lt    = icmp slt i64 %j_end, %N16
  %jr_end   = select i1 %jr_lt, i64 %j_end, i64 %N16
  %do_ntail = icmp sgt i64 %j_end, %jr_end
  br label %kc.header

kc.header:
  %kc      = phi i64 [ 0, %jc.prep ], [ %k_end, %kc.latch ]
  %kc_cond = icmp slt i64 %kc, %K
  br i1 %kc_cond, label %kc.prep, label %jc.latch

kc.prep:
  %k_rem          = sub i64 %K, %kc
  %k_lt           = icmp slt i64 %k_rem, %Kc
  %kb             = select i1 %k_lt, i64 %k_rem, i64 %Kc
  %k_end          = add i64 %kc, %kb
  %b_kc_off       = mul i64 %kc, %N
  %b_panel_off    = add i64 %b_kc_off, %jc
  %b_slice        = getelementptr inbounds float, ptr %b, i64 %b_panel_off
  call void @pack_b(ptr %b_slice, ptr %packB, i64 %kb, i64 %nb, i64 %N)
  %b_panel_stride = shl i64 %kb, 4
  %a_panel_stride = mul i64 %kb, 6
  br label %ic.header

ic.header:
  %ic      = phi i64 [ 0, %kc.prep ], [ %i_end, %ic.latch ]
  %ic_cond = icmp slt i64 %ic, %M
  br i1 %ic_cond, label %ic.prep, label %kc.latch

ic.prep:
  %m_rem       = sub i64 %M, %ic
  %m_lt        = icmp slt i64 %m_rem, %Mc
  %mb          = select i1 %m_lt, i64 %m_rem, i64 %Mc
  %i_end       = add i64 %ic, %mb
  %ir_lt       = icmp slt i64 %i_end, %M6
  %ir_end      = select i1 %ir_lt, i64 %i_end, i64 %M6
  %a_ic_off    = mul i64 %ic, %K
  %a_panel_off = add i64 %a_ic_off, %kc
  %a_slice     = getelementptr inbounds float, ptr %a, i64 %a_panel_off
  call void @pack_a(ptr %a_slice, ptr %packA, i64 %mb, i64 %kb, i64 %K)
  br label %jr.header

jr.header:
  %j       = phi i64 [ %jc, %ic.prep ],    [ %j.next, %ir.exit ]
  %b_panel = phi ptr [ %packB, %ic.prep ], [ %b_panel.next, %ir.exit ]
  %jcond   = icmp slt i64 %j, %jr_end
  br i1 %jcond, label %ir.header, label %ntail.check

ir.header:
  %i       = phi i64 [ %ic, %jr.header ],    [ %i.next, %ir.body ]
  %a_panel = phi ptr [ %packA, %jr.header ], [ %a_panel.next, %ir.body ]
  %icond   = icmp slt i64 %i, %ir_end
  br i1 %icond, label %ir.body, label %mtail.i.header

ir.body:
  %c_row_off    = mul i64 %i, %N
  %c_off        = add i64 %c_row_off, %j
  %c_tile       = getelementptr inbounds float, ptr %c, i64 %c_off
  %i.next       = add i64 %i, 6
  %do_pf        = icmp slt i64 %i.next, %ir_end
  call void @ukernel_6x16(ptr %a_panel, ptr %b_panel, ptr %c_tile, i64 %kb, i64 %N, i1 %do_pf)
  %a_panel.next = getelementptr float, ptr %a_panel, i64 %a_panel_stride
  br label %ir.header

mtail.i.header:
  %mi     = phi i64 [ %ir_end, %ir.header ], [ %mi.next, %mtail.i.latch ]
  %micond = icmp slt i64 %mi, %i_end
  br i1 %micond, label %mtail.k.preheader, label %ir.exit

mtail.k.preheader:
  %mr       = sub i64 %mi, %ir_end
  %ma_start = getelementptr inbounds float, ptr %a_panel, i64 %mr
  %mc_off   = mul i64 %mi, %N
  %mc_row   = getelementptr inbounds float, ptr %c, i64 %mc_off
  %mc_p0    = getelementptr inbounds float, ptr %mc_row, i64 %j
  %mc_p1    = getelementptr inbounds float, ptr %mc_p0, i64 8
  %mc0_init = load <8 x float>, ptr %mc_p0, align 4
  %mc1_init = load <8 x float>, ptr %mc_p1, align 4
  br label %mtail.k.header

mtail.k.header:
  %mk     = phi i64         [ 0,         %mtail.k.preheader ], [ %mk.next,     %mtail.k.body ]
  %ma_ptr = phi ptr         [ %ma_start, %mtail.k.preheader ], [ %ma_ptr.next, %mtail.k.body ]
  %mb_ptr = phi ptr         [ %b_panel,  %mtail.k.preheader ], [ %mb_ptr.next, %mtail.k.body ]
  %mc0    = phi <8 x float> [ %mc0_init, %mtail.k.preheader ], [ %mc0_next,    %mtail.k.body ]
  %mc1    = phi <8 x float> [ %mc1_init, %mtail.k.preheader ], [ %mc1_next,    %mtail.k.body ]
  %mkcond = icmp slt i64 %mk, %kb
  br i1 %mkcond, label %mtail.k.body, label %mtail.k.exit

mtail.k.body:
  %mb1_ptr     = getelementptr inbounds float, ptr %mb_ptr, i64 8
  %mb0         = load <8 x float>, ptr %mb_ptr,  align 32
  %mb1         = load <8 x float>, ptr %mb1_ptr, align 32
  %ma_s        = load float, ptr %ma_ptr, align 4
  %ma_ins      = insertelement <8 x float> poison, float %ma_s, i32 0
  %ma_v        = shufflevector <8 x float> %ma_ins, <8 x float> poison, <8 x i32> zeroinitializer
  %mc0_next    = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ma_v, <8 x float> %mb0, <8 x float> %mc0)
  %mc1_next    = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %ma_v, <8 x float> %mb1, <8 x float> %mc1)
  %ma_ptr.next = getelementptr float, ptr %ma_ptr, i64 6
  %mb_ptr.next = getelementptr float, ptr %mb_ptr, i64 16
  %mk.next     = add i64 %mk, 1
  br label %mtail.k.header

mtail.k.exit:
  store <8 x float> %mc0, ptr %mc_p0, align 4
  store <8 x float> %mc1, ptr %mc_p1, align 4
  br label %mtail.i.latch

mtail.i.latch:
  %mi.next = add i64 %mi, 1
  br label %mtail.i.header

ir.exit:
  %b_panel.next = getelementptr float, ptr %b_panel, i64 %b_panel_stride
  %j.next       = add i64 %j, 16
  br label %jr.header


ntail.check:
  br i1 %do_ntail, label %ntail.i.header, label %ic.latch

ntail.i.header:
  %ni     = phi i64 [ %ic, %ntail.check ], [ %ni.next, %ntail.i.latch ]
  %nicond = icmp slt i64 %ni, %i_end
  br i1 %nicond, label %ntail.k0.preheader, label %ic.latch

ntail.k0.preheader:
  %na_row_off = mul i64 %ni, %K
  %na_off     = add i64 %na_row_off, %kc
  %na_start   = getelementptr inbounds float, ptr %a, i64 %na_off
  %nc_off     = mul i64 %ni, %N
  %nc_row     = getelementptr inbounds float, ptr %c, i64 %nc_off
  %nc_p0      = getelementptr inbounds float, ptr %nc_row, i64 %N16
  %nc0_init   = call <8 x float> @llvm.masked.load.v8f32.p0(ptr %nc_p0, i32 4, <8 x i1> %mask0, <8 x float> zeroinitializer)
  br label %ntail.k0.header

ntail.k0.header:
  %nk0     = phi i64         [ 0,         %ntail.k0.preheader ], [ %nk0.next,     %ntail.k0.body ]
  %nb0_ptr = phi ptr         [ %b_panel,  %ntail.k0.preheader ], [ %nb0_ptr.next, %ntail.k0.body ]
  %nc0     = phi <8 x float> [ %nc0_init, %ntail.k0.preheader ], [ %nc0_next,     %ntail.k0.body ]
  %nk0cond = icmp slt i64 %nk0, %kb
  br i1 %nk0cond, label %ntail.k0.body, label %ntail.k0.exit

ntail.k0.body:
  %nb0          = load <8 x float>, ptr %nb0_ptr, align 32
  %npa0         = getelementptr inbounds float, ptr %na_start, i64 %nk0
  %na0_s        = load float, ptr %npa0, align 4
  %na0_ins      = insertelement <8 x float> poison, float %na0_s, i32 0
  %na0_v        = shufflevector <8 x float> %na0_ins, <8 x float> poison, <8 x i32> zeroinitializer
  %nc0_next     = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %na0_v, <8 x float> %nb0, <8 x float> %nc0)
  %nb0_ptr.next = getelementptr float, ptr %nb0_ptr, i64 16
  %nk0.next     = add i64 %nk0, 1
  br label %ntail.k0.header

ntail.k0.exit:
  call void @llvm.masked.store.v8f32.p0(<8 x float> %nc0, ptr %nc_p0, i32 4, <8 x i1> %mask0)
  br i1 %has_remN_hi, label %ntail.k1.preheader, label %ntail.i.latch

ntail.k1.preheader:
  %nc_p1     = getelementptr inbounds float, ptr %nc_p0, i64 8
  %nc1_init  = call <8 x float> @llvm.masked.load.v8f32.p0(ptr %nc_p1, i32 4, <8 x i1> %mask1, <8 x float> zeroinitializer)
  %nb1_start = getelementptr inbounds float, ptr %b_panel, i64 8
  br label %ntail.k1.header

ntail.k1.header:
  %nk1     = phi i64         [ 0,          %ntail.k1.preheader ], [ %nk1.next,     %ntail.k1.body ]
  %nb1_ptr = phi ptr         [ %nb1_start, %ntail.k1.preheader ], [ %nb1_ptr.next, %ntail.k1.body ]
  %nc1     = phi <8 x float> [ %nc1_init,  %ntail.k1.preheader ], [ %nc1_next,     %ntail.k1.body ]
  %nk1cond = icmp slt i64 %nk1, %kb
  br i1 %nk1cond, label %ntail.k1.body, label %ntail.k1.exit

ntail.k1.body:
  %nb1          = load <8 x float>, ptr %nb1_ptr, align 32
  %npa1         = getelementptr inbounds float, ptr %na_start, i64 %nk1
  %na1_s        = load float, ptr %npa1, align 4
  %na1_ins      = insertelement <8 x float> poison, float %na1_s, i32 0
  %na1_v        = shufflevector <8 x float> %na1_ins, <8 x float> poison, <8 x i32> zeroinitializer
  %nc1_next     = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %na1_v, <8 x float> %nb1, <8 x float> %nc1)
  %nb1_ptr.next = getelementptr float, ptr %nb1_ptr, i64 16
  %nk1.next     = add i64 %nk1, 1
  br label %ntail.k1.header

ntail.k1.exit:
  call void @llvm.masked.store.v8f32.p0(<8 x float> %nc1, ptr %nc_p1, i32 4, <8 x i1> %mask1)
  br label %ntail.i.latch

ntail.i.latch:
  %ni.next = add i64 %ni, 1
  br label %ntail.i.header

ic.latch:
  br label %ic.header

kc.latch:
  br label %kc.header

jc.latch:
  br label %jc.header

cleanup:
  call void @free(ptr %packB)
  call void @free(ptr %packA)
  br label %exit

exit:
  ret void
}

;  Multi-threaded wrapper partitioning M across pthreads 
define internal ptr @gemm_worker(ptr %arg) {
entry:
  %p_a  = getelementptr inbounds %GemmTask, ptr %arg, i64 0, i32 0
  %p_b  = getelementptr inbounds %GemmTask, ptr %arg, i64 0, i32 1
  %p_c  = getelementptr inbounds %GemmTask, ptr %arg, i64 0, i32 2
  %p_M  = getelementptr inbounds %GemmTask, ptr %arg, i64 0, i32 3
  %p_N  = getelementptr inbounds %GemmTask, ptr %arg, i64 0, i32 4
  %p_K  = getelementptr inbounds %GemmTask, ptr %arg, i64 0, i32 5
  %p_Nc = getelementptr inbounds %GemmTask, ptr %arg, i64 0, i32 6
  %p_Mc = getelementptr inbounds %GemmTask, ptr %arg, i64 0, i32 7
  %p_Kc = getelementptr inbounds %GemmTask, ptr %arg, i64 0, i32 8

  %a  = load ptr, ptr %p_a,  align 8
  %b  = load ptr, ptr %p_b,  align 8
  %c  = load ptr, ptr %p_c,  align 8
  %M  = load i64, ptr %p_M,  align 8
  %N  = load i64, ptr %p_N,  align 8
  %K  = load i64, ptr %p_K,  align 8
  %Nc = load i64, ptr %p_Nc, align 8
  %Mc = load i64, ptr %p_Mc, align 8
  %Kc = load i64, ptr %p_Kc, align 8

  call void @gemm(ptr %a, ptr %b, ptr %c, i64 %M, i64 %N, i64 %K, i64 %Nc, i64 %Mc, i64 %Kc)
  ret ptr null
}

define void @gemm_mt(ptr noalias %a, ptr noalias %b, ptr noalias %c,
                     i64 %M, i64 %N, i64 %K,
                     i64 %Nc, i64 %Mc, i64 %Kc, i64 %nthreads) {
entry:
  %m_bad = icmp sle i64 %M, 0
  br i1 %m_bad, label %exit, label %check_t

check_t:
  %t_lt1 = icmp slt i64 %nthreads, 1
  %T     = select i1 %t_lt1, i64 1, i64 %nthreads
  %is_1  = icmp eq i64 %T, 1
  br i1 %is_1, label %single, label %mt_prep

single:
  call void @gemm(ptr %a, ptr %b, ptr %c, i64 %M, i64 %N, i64 %K, i64 %Nc, i64 %Mc, i64 %Kc)
  ret void

mt_prep:
  %tids  = alloca i64, i64 %T, align 8
  %tasks = alloca %GemmTask, i64 %T, align 8
  %tiles = sdiv i64 %M, 6
  %T_m1  = sub i64 %T, 1
  br label %spawn.header

spawn.header:
  %t     = phi i64 [ 1, %mt_prep ], [ %t.next, %spawn.body ]
  %scond = icmp slt i64 %t, %T
  br i1 %scond, label %spawn.body, label %run_main

spawn.body:
  %t_next_idx = add i64 %t, 1
  %mul0       = mul i64 %t, %tiles
  %tile_s     = sdiv i64 %mul0, %T
  %m_start    = mul i64 %tile_s, 6

  %is_last    = icmp eq i64 %t, %T_m1
  %mul1       = mul i64 %t_next_idx, %tiles
  %tile_e     = sdiv i64 %mul1, %T
  %m_end_mid  = mul i64 %tile_e, 6
  %m_end      = select i1 %is_last, i64 %M, i64 %m_end_mid
  %m_chunk    = sub i64 %m_end, %m_start

  %a_off = mul i64 %m_start, %K
  %a_t   = getelementptr inbounds float, ptr %a, i64 %a_off
  %c_off = mul i64 %m_start, %N
  %c_t   = getelementptr inbounds float, ptr %c, i64 %c_off

  %task_p = getelementptr inbounds %GemmTask, ptr %tasks, i64 %t
  %f0 = getelementptr inbounds %GemmTask, ptr %task_p, i64 0, i32 0
  %f1 = getelementptr inbounds %GemmTask, ptr %task_p, i64 0, i32 1
  %f2 = getelementptr inbounds %GemmTask, ptr %task_p, i64 0, i32 2
  %f3 = getelementptr inbounds %GemmTask, ptr %task_p, i64 0, i32 3
  %f4 = getelementptr inbounds %GemmTask, ptr %task_p, i64 0, i32 4
  %f5 = getelementptr inbounds %GemmTask, ptr %task_p, i64 0, i32 5
  %f6 = getelementptr inbounds %GemmTask, ptr %task_p, i64 0, i32 6
  %f7 = getelementptr inbounds %GemmTask, ptr %task_p, i64 0, i32 7
  %f8 = getelementptr inbounds %GemmTask, ptr %task_p, i64 0, i32 8
  store ptr %a_t,     ptr %f0, align 8
  store ptr %b,       ptr %f1, align 8
  store ptr %c_t,     ptr %f2, align 8
  store i64 %m_chunk, ptr %f3, align 8
  store i64 %N,       ptr %f4, align 8
  store i64 %K,       ptr %f5, align 8
  store i64 %Nc,      ptr %f6, align 8
  store i64 %Mc,      ptr %f7, align 8
  store i64 %Kc,      ptr %f8, align 8

  %tid_p = getelementptr inbounds i64, ptr %tids, i64 %t
  call i32 @pthread_create(ptr %tid_p, ptr null, ptr @gemm_worker, ptr %task_p)

  %t.next = add i64 %t, 1
  br label %spawn.header

run_main:
  %t0_tiles = sdiv i64 %tiles, %T
  %m0_chunk = mul i64 %t0_tiles, 6
  call void @gemm(ptr %a, ptr %b, ptr %c, i64 %m0_chunk, i64 %N, i64 %K, i64 %Nc, i64 %Mc, i64 %Kc)
  br label %join.header

join.header:
  %j     = phi i64 [ 1, %run_main ], [ %j.next, %join.body ]
  %jcond = icmp slt i64 %j, %T
  br i1 %jcond, label %join.body, label %exit

join.body:
  %jp  = getelementptr inbounds i64, ptr %tids, i64 %j
  %tid = load i64, ptr %jp, align 8
  call i32 @pthread_join(i64 %tid, ptr null)
  %j.next = add i64 %j, 1
  br label %join.header

exit:
  ret void
}

define i32 @ll_main(i32 %argc, ptr %argv) {
entry:
  %has_args = icmp sge i32 %argc, 4
  br i1 %has_args, label %parse_args, label %usage_err

usage_err:
  call i32 (ptr, ...) @printf(ptr @usage)
  ret i32 1

parse_args:
  %p_argv1 = getelementptr inbounds ptr, ptr %argv, i64 1
  %arg1    = load ptr, ptr %p_argv1, align 8
  %NC      = call i64 @atoll(ptr %arg1) ; magic number 2048

  %p_argv2 = getelementptr inbounds ptr, ptr %argv, i64 2
  %arg2    = load ptr, ptr %p_argv2, align 8
  %MC      = call i64 @atoll(ptr %arg2) ; magic number 288

  %p_argv3 = getelementptr inbounds ptr, ptr %argv, i64 3
  %arg3    = load ptr, ptr %p_argv3, align 8
  %KC      = call i64 @atoll(ptr %arg3) ; magic number 384

  %nc_pos  = icmp sgt i64 %NC, 0
  %mc_pos  = icmp sgt i64 %MC, 0
  %kc_pos  = icmp sgt i64 %KC, 0
  %nc_rem  = srem i64 %NC, 16
  %nc_ok   = icmp eq i64 %nc_rem, 0
  %mc_rem  = srem i64 %MC, 6
  %mc_ok   = icmp eq i64 %mc_rem, 0

  %ok1     = and i1 %nc_pos, %mc_pos
  %ok2     = and i1 %ok1, %kc_pos
  %ok3     = and i1 %ok2, %nc_ok
  %ok4     = and i1 %ok3, %mc_ok
  br i1 %ok4, label %run, label %bad_args

bad_args:
  call i32 (ptr, ...) @printf(ptr @err_args)
  ret i32 1

run:
  %M = add i64 0, 4096
  %N = add i64 0, 4096
  %K = add i64 0, 4096

  %size_a_elems = mul i64 %M, %K
  %size_a_bytes = mul i64 %size_a_elems, 4
  %size_b_elems = mul i64 %K, %N
  %size_b_bytes = mul i64 %size_b_elems, 4
  %size_c_elems = mul i64 %M, %N
  %size_c_bytes = mul i64 %size_c_elems, 4

  %mat1 = call ptr @malloc(i64 %size_a_bytes)
  %mat2 = call ptr @malloc(i64 %size_b_bytes)
  %mat3 = call ptr @malloc(i64 %size_c_bytes)

  call void @llvm.memset.p0.i64(ptr %mat1, i8 0, i64 %size_a_bytes, i1 false)
  call void @llvm.memset.p0.i64(ptr %mat2, i8 0, i64 %size_b_bytes, i1 false)
  call void @llvm.memset.p0.i64(ptr %mat3, i8 0, i64 %size_c_bytes, i1 false)

  store float 3.0, ptr %mat1, align 4
  store float 4.0, ptr %mat2, align 4

  call void @gemm(ptr %mat1, ptr %mat2, ptr %mat3, i64 %M, i64 %N, i64 %K, i64 %NC, i64 %MC, i64 %KC)

  %res00 = load float, ptr %mat3, align 4
  %res00.d = fpext float %res00 to double
  call i32 (ptr, ...) @printf(ptr @fmt, double %res00.d)

  call void @free(ptr %mat1)
  call void @free(ptr %mat2)
  call void @free(ptr %mat3)

  ret i32 0
}

attributes #0 = { "target-features"="+avx2,+fma" }
!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.vectorize.enable", i1 false}
!2 = distinct !{!2, !1}