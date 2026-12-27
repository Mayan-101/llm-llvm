target triple = "x86_64-pc-linux-gnu"
@fmt = private unnamed_addr constant [18 x i8] c"o[0]=%f  S[0]=%f\0A\00", align 1

declare ptr @malloc(i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare <8 x float> @llvm.fmuladd.v8f32(<8 x float>, <8 x float>, <8 x float>)

; Assumes %dimk is a multiple of 32 (Qwen3.5-0.8B uses head_dim = 128).
; Only a psychopath will use a non-multiple of 32

define void @DeltaNetDecodeHead( ptr noalias %S, ptr noalias %q, ptr noalias %k, ptr noalias %v, ptr noalias %o, float %beta, float %alpha, i64 %dimk) #0 {
entry:
  %a_ins   = insertelement <8 x float> poison, float %alpha, i32 0
  %v_alpha = shufflevector <8 x float> %a_ins, <8 x float> poison, <8 x i32> zeroinitializer

  %b_ins   = insertelement <8 x float> poison, float %beta, i32 0
  %v_beta  = shufflevector <8 x float> %b_ins, <8 x float> poison, <8 x i32> zeroinitializer
  br label %jloop.header

jloop.header:
  %j     = phi i64 [ 0,  %entry ], [ %j.next,     %jloop.latch ]
  %vp    = phi ptr [ %v, %entry ], [ %vp.next,    %jloop.latch ]
  %op    = phi ptr [ %o, %entry ], [ %op.next,    %jloop.latch ]
  %S_col = phi ptr [ %S, %entry ], [ %S_col.next, %jloop.latch ]
  %condj = icmp slt i64 %j, %dimk
  br i1 %condj, label %iloopPass1.header, label %exit


iloopPass1.header:
  %i     = phi i64         [ 0,               %jloop.header ], [ %i.next,  %iloopPass1.body ]
  %kp1   = phi ptr         [ %k,              %jloop.header ], [ %kp1.n,   %iloopPass1.body ]
  %Sp1_r = phi ptr         [ %S_col,          %jloop.header ], [ %Sp1_r.n, %iloopPass1.body ]
  %p0    = phi <8 x float> [ zeroinitializer, %jloop.header ], [ %p0.next, %iloopPass1.body ]
  %p1    = phi <8 x float> [ zeroinitializer, %jloop.header ], [ %p1.next, %iloopPass1.body ]
  %p2    = phi <8 x float> [ zeroinitializer, %jloop.header ], [ %p2.next, %iloopPass1.body ]
  %p3    = phi <8 x float> [ zeroinitializer, %jloop.header ], [ %p3.next, %iloopPass1.body ]
  %condi = icmp slt i64 %i, %dimk
  br i1 %condi, label %iloopPass1.body, label %jloop.updatePass2

iloopPass1.body:
  %k_s     = load float, ptr %kp1, align 4
  %k_ins   = insertelement <8 x float> poison, float %k_s, i32 0
  %kv      = shufflevector <8 x float> %k_ins, <8 x float> poison, <8 x i32> zeroinitializer
  
  %SvT0    = load <8 x float>, ptr %Sp1_r, align 4
  %Sp1_1  = getelementptr inbounds float, ptr %Sp1_r, i64 8
  %SvT1    = load <8 x float>, ptr %Sp1_1, align 4
  %Sp1_2  = getelementptr inbounds float, ptr %Sp1_1, i64 8
  %SvT2    = load <8 x float>, ptr %Sp1_2, align 4
  %Sp1_3  = getelementptr inbounds float, ptr %Sp1_2, i64 8
  %SvT3    = load <8 x float>, ptr %Sp1_3, align 4

  %p0.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %kv, <8 x float> %SvT0, <8 x float> %p0)
  %p1.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %kv, <8 x float> %SvT1, <8 x float> %p1)
  %p2.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %kv, <8 x float> %SvT2, <8 x float> %p2)
  %p3.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %kv, <8 x float> %SvT3, <8 x float> %p3)

  %kp1.n   = getelementptr float, ptr %kp1,   i64 1
  %Sp1_r.n = getelementptr float, ptr %Sp1_r, i64 %dimk
  %i.next  = add i64 %i, 1
  br label %iloopPass1.header


jloop.updatePass2:
  %v0    = load <8 x float>, ptr %vp, align 4
  %vp_1 = getelementptr inbounds float, ptr %vp, i64 8
  %v1    = load <8 x float>, ptr %vp_1, align 4
  %vp_2 = getelementptr inbounds float, ptr %vp_1, i64 8
  %v2    = load <8 x float>, ptr %vp_2, align 4
  %vp_3 = getelementptr inbounds float, ptr %vp_2, i64 8
  %v3    = load <8 x float>, ptr %vp_3, align 4

  %neg_a   = fneg <8 x float> %v_alpha
  %d0    = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %neg_a, <8 x float> %p0, <8 x float> %v0)
  %d1    = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %neg_a, <8 x float> %p1, <8 x float> %v1)
  %d2    = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %neg_a, <8 x float> %p2, <8 x float> %v2)
  %d3    = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %neg_a, <8 x float> %p3, <8 x float> %v3)
  %ud0   = fmul <8 x float> %d0, %v_beta
  %ud1   = fmul <8 x float> %d1, %v_beta
  %ud2   = fmul <8 x float> %d2, %v_beta
  %ud3   = fmul <8 x float> %d3, %v_beta
  br label %iloopPass2.header

iloopPass2.header:
  %i2     = phi i64         [ 0,               %jloop.updatePass2 ], [ %i2.next, %iloopPass2.body ]
  %kp2    = phi ptr         [ %k,              %jloop.updatePass2 ], [ %kp2.n,   %iloopPass2.body ]
  %qp2    = phi ptr         [ %q,              %jloop.updatePass2 ], [ %qp2.n,   %iloopPass2.body ]
  %Sp2_r  = phi ptr         [ %S_col,          %jloop.updatePass2 ], [ %Sp2_r.n, %iloopPass2.body ]
  %o0     = phi <8 x float> [ zeroinitializer, %jloop.updatePass2 ], [ %o0.next, %iloopPass2.body ]
  %o1     = phi <8 x float> [ zeroinitializer, %jloop.updatePass2 ], [ %o1.next, %iloopPass2.body ]
  %o2     = phi <8 x float> [ zeroinitializer, %jloop.updatePass2 ], [ %o2.next, %iloopPass2.body ]
  %o3     = phi <8 x float> [ zeroinitializer, %jloop.updatePass2 ], [ %o3.next, %iloopPass2.body ]
  %condi2 = icmp slt i64 %i2, %dimk
  br i1 %condi2, label %iloopPass2.body, label %jloop.latch

iloopPass2.body:
  %k_s2    = load float, ptr %kp2, align 4
  %k_ins2  = insertelement <8 x float> poison, float %k_s2, i32 0
  %kv2     = shufflevector <8 x float> %k_ins2, <8 x float> poison, <8 x i32> zeroinitializer

  %q_s2    = load float, ptr %qp2, align 4
  %q_ins2  = insertelement <8 x float> poison, float %q_s2, i32 0
  %qv2     = shufflevector <8 x float> %q_ins2, <8 x float> poison, <8 x i32> zeroinitializer

  %SvT0_2  = load <8 x float>, ptr %Sp2_r, align 4
  %Sp2_1  = getelementptr inbounds float, ptr %Sp2_r, i64 8
  %SvT1_2  = load <8 x float>, ptr %Sp2_1, align 4
  %Sp2_2  = getelementptr inbounds float, ptr %Sp2_1, i64 8
  %SvT2_2  = load <8 x float>, ptr %Sp2_2, align 4
  %Sp2_3  = getelementptr inbounds float, ptr %Sp2_2, i64 8
  %SvT3_2  = load <8 x float>, ptr %Sp2_3, align 4

  %As0     = fmul <8 x float> %SvT0_2, %v_alpha
  %As1     = fmul <8 x float> %SvT1_2, %v_alpha
  %As2     = fmul <8 x float> %SvT2_2, %v_alpha
  %As3     = fmul <8 x float> %SvT3_2, %v_alpha

  %s0      = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %kv2, <8 x float> %ud0, <8 x float> %As0)
  %s1      = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %kv2, <8 x float> %ud1, <8 x float> %As1)
  %s2      = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %kv2, <8 x float> %ud2, <8 x float> %As2)
  %s3      = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %kv2, <8 x float> %ud3, <8 x float> %As3)

  store <8 x float> %s0, ptr %Sp2_r,  align 4
  store <8 x float> %s1, ptr %Sp2_1, align 4
  store <8 x float> %s2, ptr %Sp2_2, align 4
  store <8 x float> %s3, ptr %Sp2_3, align 4

  %o0.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %qv2, <8 x float> %s0, <8 x float> %o0)
  %o1.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %qv2, <8 x float> %s1, <8 x float> %o1)
  %o2.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %qv2, <8 x float> %s2, <8 x float> %o2)
  %o3.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %qv2, <8 x float> %s3, <8 x float> %o3)

  %kp2.n   = getelementptr float, ptr %kp2,   i64 1
  %qp2.n   = getelementptr float, ptr %qp2,   i64 1
  %Sp2_r.n = getelementptr float, ptr %Sp2_r, i64 %dimk
  %i2.next = add i64 %i2, 1
  br label %iloopPass2.header

jloop.latch:
  %op_1      = getelementptr inbounds float, ptr %op, i64 8
  %op_2      = getelementptr inbounds float, ptr %op_1, i64 8
  %op_3      = getelementptr inbounds float, ptr %op_2, i64 8
  store <8 x float> %o0, ptr %op,   align 4
  store <8 x float> %o1, ptr %op_1, align 4
  store <8 x float> %o2, ptr %op_2, align 4
  store <8 x float> %o3, ptr %op_3, align 4

  %vp.next    = getelementptr float, ptr %vp,    i64 32
  %op.next    = getelementptr float, ptr %op,    i64 32
  %S_col.next = getelementptr float, ptr %S_col, i64 32
  %j.next     = add i64 %j, 32
  br label %jloop.header

exit:
  ret void
}


define i32 @main() {
entry:
  ; dimk = 512 -> S: 512*512*4 = 1048576 B; q,k,v,o: 512*4 = 2048 B each
  %S = call ptr @malloc(i64 1048576)
  %q = call ptr @malloc(i64 2048)
  %k = call ptr @malloc(i64 2048)
  %v = call ptr @malloc(i64 2048)
  %o = call ptr @malloc(i64 2048)
  br label %init_s.header

init_s.header:
  %si    = phi i64 [ 0, %entry ], [ %si.next, %init_s.body ]
  %scond = icmp slt i64 %si, 262144
  br i1 %scond, label %init_s.body, label %init_vec.header

init_s.body:
  %sp = getelementptr inbounds float, ptr %S, i64 %si
  store float 0.0625, ptr %sp, align 4
  %si.next = add i64 %si, 1
  br label %init_s.header

init_vec.header:
  %vi    = phi i64 [ 0, %init_s.header ], [ %vi.next, %init_vec.body ]
  %vcond = icmp slt i64 %vi, 512
  br i1 %vcond, label %init_vec.body, label %run

init_vec.body:
  %qp = getelementptr inbounds float, ptr %q, i64 %vi
  %kp = getelementptr inbounds float, ptr %k, i64 %vi
  %vp = getelementptr inbounds float, ptr %v, i64 %vi
  %op = getelementptr inbounds float, ptr %o, i64 %vi
  store float 0.0625, ptr %qp, align 4
  store float 0.0625, ptr %kp, align 4
  store float 1.0,    ptr %vp, align 4
  store float 0.0,    ptr %op, align 4
  %vi.next = add i64 %vi, 1
  br label %init_vec.header

run:
  ; beta = 0.5, alpha = 0.75, dimk = 512
  call void @DeltaNetDecodeHead(
      ptr %S, ptr %q, ptr %k, ptr %v, ptr %o,
      float 0.5, float 0.75, i64 512)

  %o0_f = load float, ptr %o, align 4
  %s0_f = load float, ptr %S, align 4
  %o0_d = fpext float %o0_f to double
  %s0_d = fpext float %s0_f to double
  call i32 (ptr, ...) @printf(ptr @fmt, double %o0_d, double %s0_d)

  call void @free(ptr %S)
  call void @free(ptr %q)
  call void @free(ptr %k)
  call void @free(ptr %v)
  call void @free(ptr %o)
  ret i32 0
}