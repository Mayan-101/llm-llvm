target triple = "x86_64-pc-linux-gnu"

%GemvTask = type { ptr, ptr, ptr, i64, i64 }

declare <8 x float> @llvm.fmuladd.v8f32(<8 x float>, <8 x float>, <8 x float>)
declare float @llvm.fmuladd.f32(float, float, float)
declare float @llvm.vector.reduce.fadd.v8f32(float, <8 x float>)
declare void @llvm.x86.sse2.pause()

; Separate 64-byte cache lines to eliminate false sharing between dispatch and done
@g_pool_nthreads   = internal global i64 0, align 64
@g_pool_fn         = internal global ptr null, align 8
@g_pool_ctx        = internal global ptr null, align 8
@g_pool_gen        = internal global i64 0, align 64
@g_pool_done       = internal global i64 0, align 64
@g_pool_tids       = internal global [16 x i64] zeroinitializer, align 64
@g_pool_worker_ids = internal global [16 x i64] zeroinitializer, align 64

declare i32 @pthread_create(ptr, ptr, ptr, ptr)
declare i32 @pthread_join(i64, ptr)

define internal void @ukernel_gemv_4x16(ptr noalias %w0, ptr noalias %x, ptr noalias %y, i64 %K) #0 {
entry:
  %w1  = getelementptr inbounds float, ptr %w0, i64 %K
  %w2  = getelementptr inbounds float, ptr %w1, i64 %K
  %w3  = getelementptr inbounds float, ptr %w2, i64 %K
  %k16 = and i64 %K, -16
  br label %kloop16.header

kloop16.header:
  %k     = phi i64         [ 0,               %entry ], [ %k.next,     %kloop16.body ]
  %w0p   = phi ptr         [ %w0,             %entry ], [ %w0p.next,   %kloop16.body ]
  %w1p   = phi ptr         [ %w1,             %entry ], [ %w1p.next,   %kloop16.body ]
  %w2p   = phi ptr         [ %w2,             %entry ], [ %w2p.next,   %kloop16.body ]
  %w3p   = phi ptr         [ %w3,             %entry ], [ %w3p.next,   %kloop16.body ]
  %xp    = phi ptr         [ %x,              %entry ], [ %xp.next,    %kloop16.body ]
  %acc00 = phi <8 x float> [ zeroinitializer, %entry ], [ %acc00.next, %kloop16.body ]
  %acc01 = phi <8 x float> [ zeroinitializer, %entry ], [ %acc01.next, %kloop16.body ]
  %acc10 = phi <8 x float> [ zeroinitializer, %entry ], [ %acc10.next, %kloop16.body ]
  %acc11 = phi <8 x float> [ zeroinitializer, %entry ], [ %acc11.next, %kloop16.body ]
  %acc20 = phi <8 x float> [ zeroinitializer, %entry ], [ %acc20.next, %kloop16.body ]
  %acc21 = phi <8 x float> [ zeroinitializer, %entry ], [ %acc21.next, %kloop16.body ]
  %acc30 = phi <8 x float> [ zeroinitializer, %entry ], [ %acc30.next, %kloop16.body ]
  %acc31 = phi <8 x float> [ zeroinitializer, %entry ], [ %acc31.next, %kloop16.body ]

  %kcond = icmp slt i64 %k, %k16
  br i1 %kcond, label %kloop16.body, label %reduce

kloop16.body:
  %x0v  = load <8 x float>, ptr %xp,  align 4
  %w00v = load <8 x float>, ptr %w0p, align 4
  %w01v = load <8 x float>, ptr %w1p, align 4
  %w02v = load <8 x float>, ptr %w2p, align 4
  %w03v = load <8 x float>, ptr %w3p, align 4

  %acc00.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w00v, <8 x float> %x0v, <8 x float> %acc00)
  %acc10.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w01v, <8 x float> %x0v, <8 x float> %acc10)
  %acc20.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w02v, <8 x float> %x0v, <8 x float> %acc20)
  %acc30.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w03v, <8 x float> %x0v, <8 x float> %acc30)

  %x1p  = getelementptr inbounds float, ptr %xp,  i64 8
  %w0p1 = getelementptr inbounds float, ptr %w0p, i64 8
  %w1p1 = getelementptr inbounds float, ptr %w1p, i64 8
  %w2p1 = getelementptr inbounds float, ptr %w2p, i64 8
  %w3p1 = getelementptr inbounds float, ptr %w3p, i64 8

  %x1v  = load <8 x float>, ptr %x1p,  align 4
  %w10v = load <8 x float>, ptr %w0p1, align 4
  %w11v = load <8 x float>, ptr %w1p1, align 4
  %w12v = load <8 x float>, ptr %w2p1, align 4
  %w13v = load <8 x float>, ptr %w3p1, align 4

  %acc01.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w10v, <8 x float> %x1v, <8 x float> %acc01)
  %acc11.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w11v, <8 x float> %x1v, <8 x float> %acc11)
  %acc21.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w12v, <8 x float> %x1v, <8 x float> %acc21)
  %acc31.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w13v, <8 x float> %x1v, <8 x float> %acc31)

  %xp.next  = getelementptr float, ptr %xp,  i64 16
  %w0p.next = getelementptr float, ptr %w0p, i64 16
  %w1p.next = getelementptr float, ptr %w1p, i64 16
  %w2p.next = getelementptr float, ptr %w2p, i64 16
  %w3p.next = getelementptr float, ptr %w3p, i64 16
  %k.next   = add i64 %k, 16
  br label %kloop16.header

reduce:
  %v0 = fadd reassoc <8 x float> %acc00, %acc01
  %v1 = fadd reassoc <8 x float> %acc10, %acc11
  %v2 = fadd reassoc <8 x float> %acc20, %acc21
  %v3 = fadd reassoc <8 x float> %acc30, %acc31

  %s0 = call reassoc float @llvm.vector.reduce.fadd.v8f32(float -0.0, <8 x float> %v0)
  %s1 = call reassoc float @llvm.vector.reduce.fadd.v8f32(float -0.0, <8 x float> %v1)
  %s2 = call reassoc float @llvm.vector.reduce.fadd.v8f32(float -0.0, <8 x float> %v2)
  %s3 = call reassoc float @llvm.vector.reduce.fadd.v8f32(float -0.0, <8 x float> %v3)
  br label %ktail.header

ktail.header:
  %kt  = phi i64   [ %k,   %reduce ], [ %kt.n,  %ktail.body ]
  %tw0 = phi ptr   [ %w0p, %reduce ], [ %tw0.n, %ktail.body ]
  %tw1 = phi ptr   [ %w1p, %reduce ], [ %tw1.n, %ktail.body ]
  %tw2 = phi ptr   [ %w2p, %reduce ], [ %tw2.n, %ktail.body ]
  %tw3 = phi ptr   [ %w3p, %reduce ], [ %tw3.n, %ktail.body ]
  %tx  = phi ptr   [ %xp,  %reduce ], [ %tx.n,  %ktail.body ]
  %y0  = phi float [ %s0,  %reduce ], [ %y0.n,  %ktail.body ]
  %y1  = phi float [ %s1,  %reduce ], [ %y1.n,  %ktail.body ]
  %y2  = phi float [ %s2,  %reduce ], [ %y2.n,  %ktail.body ]
  %y3  = phi float [ %s3,  %reduce ], [ %y3.n,  %ktail.body ]

  %ktcond = icmp slt i64 %kt, %K
  br i1 %ktcond, label %ktail.body, label %exit

ktail.body:
  %dx   = load float, ptr %tx,  align 4
  %dw0  = load float, ptr %tw0, align 4
  %dw1  = load float, ptr %tw1, align 4
  %dw2  = load float, ptr %tw2, align 4
  %dw3  = load float, ptr %tw3, align 4

  %y0.n = call float @llvm.fmuladd.f32(float %dw0, float %dx, float %y0)
  %y1.n = call float @llvm.fmuladd.f32(float %dw1, float %dx, float %y1)
  %y2.n = call float @llvm.fmuladd.f32(float %dw2, float %dx, float %y2)
  %y3.n = call float @llvm.fmuladd.f32(float %dw3, float %dx, float %y3)

  %tw0.n = getelementptr float, ptr %tw0, i64 1
  %tw1.n = getelementptr float, ptr %tw1, i64 1
  %tw2.n = getelementptr float, ptr %tw2, i64 1
  %tw3.n = getelementptr float, ptr %tw3, i64 1
  %tx.n  = getelementptr float, ptr %tx,  i64 1
  %kt.n  = add i64 %kt, 1
  br label %ktail.header

exit:
  %yp1 = getelementptr inbounds float, ptr %y, i64 1
  %yp2 = getelementptr inbounds float, ptr %y, i64 2
  %yp3 = getelementptr inbounds float, ptr %y, i64 3
  store float %y0, ptr %y,   align 4
  store float %y1, ptr %yp1, align 4
  store float %y2, ptr %yp2, align 4
  store float %y3, ptr %yp3, align 4
  ret void
}

define internal void @ukernel_gemv_1x16(ptr noalias %w0, ptr noalias %x, ptr noalias %y, i64 %K) #0 {
entry:
  %k16 = and i64 %K, -16
  br label %kloop16.header

kloop16.header:
  %k    = phi i64         [ 0,               %entry ], [ %k.next,    %kloop16.body ]
  %w0p  = phi ptr         [ %w0,             %entry ], [ %w0p.next,  %kloop16.body ]
  %xp   = phi ptr         [ %x,              %entry ], [ %xp.next,   %kloop16.body ]
  %acc0 = phi <8 x float> [ zeroinitializer, %entry ], [ %acc0.next, %kloop16.body ]
  %acc1 = phi <8 x float> [ zeroinitializer, %entry ], [ %acc1.next, %kloop16.body ]

  %kcond = icmp slt i64 %k, %k16
  br i1 %kcond, label %kloop16.body, label %reduce

kloop16.body:
  %x0v       = load <8 x float>, ptr %xp,  align 4
  %w00v      = load <8 x float>, ptr %w0p, align 4
  %acc0.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w00v, <8 x float> %x0v, <8 x float> %acc0)

  %x1p       = getelementptr inbounds float, ptr %xp,  i64 8
  %w0p1      = getelementptr inbounds float, ptr %w0p, i64 8
  %x1v       = load <8 x float>, ptr %x1p,  align 4
  %w10v      = load <8 x float>, ptr %w0p1, align 4
  %acc1.next = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w10v, <8 x float> %x1v, <8 x float> %acc1)

  %xp.next   = getelementptr float, ptr %xp,  i64 16
  %w0p.next  = getelementptr float, ptr %w0p, i64 16
  %k.next    = add i64 %k, 16
  br label %kloop16.header

reduce:
  %v0 = fadd reassoc <8 x float> %acc0, %acc1
  %s0 = call reassoc float @llvm.vector.reduce.fadd.v8f32(float -0.0, <8 x float> %v0)
  br label %ktail.header

ktail.header:
  %kt  = phi i64   [ %k,   %reduce ], [ %kt.n,  %ktail.body ]
  %tw0 = phi ptr   [ %w0p, %reduce ], [ %tw0.n, %ktail.body ]
  %tx  = phi ptr   [ %xp,  %reduce ], [ %tx.n,  %ktail.body ]
  %y0  = phi float [ %s0,  %reduce ], [ %y0.n,  %ktail.body ]

  %ktcond = icmp slt i64 %kt, %K
  br i1 %ktcond, label %ktail.body, label %exit

ktail.body:
  %dx    = load float, ptr %tx,  align 4
  %dw0   = load float, ptr %tw0, align 4
  %y0.n  = call float @llvm.fmuladd.f32(float %dw0, float %dx, float %y0)
  %tw0.n = getelementptr float, ptr %tw0, i64 1
  %tx.n  = getelementptr float, ptr %tx,  i64 1
  %kt.n  = add i64 %kt, 1
  br label %ktail.header

exit:
  store float %y0, ptr %y, align 4
  ret void
}

define void @gemv_single(ptr noalias %w, ptr noalias %x, ptr noalias %y, i64 %N, i64 %K) #0 {
entry:
  %n_pos = icmp sgt i64 %N, 0
  %k_pos = icmp sgt i64 %K, 0
  %ok    = and i1 %n_pos, %k_pos
  br i1 %ok, label %prep, label %exit

prep:
  %N4 = and i64 %N, -4
  %k4 = shl i64 %K, 2
  br label %loop.header

loop.header:
  %i    = phi i64 [ 0,  %prep ], [ %i.next,  %loop.body ]
  %wp   = phi ptr [ %w, %prep ], [ %wp.next, %loop.body ]
  %yp   = phi ptr [ %y, %prep ], [ %yp.next, %loop.body ]
  %cond = icmp slt i64 %i, %N4
  br i1 %cond, label %loop.body, label %ntail.header

loop.body:
  call void @ukernel_gemv_4x16(ptr %wp, ptr %x, ptr %yp, i64 %K)
  %wp.next = getelementptr float, ptr %wp, i64 %k4
  %yp.next = getelementptr float, ptr %yp, i64 4
  %i.next  = add i64 %i, 4
  br label %loop.header

ntail.header:
  %ti    = phi i64 [ %i,  %loop.header ], [ %ti.next,  %ntail.body ]
  %wpt   = phi ptr [ %wp, %loop.header ], [ %wpt.next, %ntail.body ]
  %ypt   = phi ptr [ %yp, %loop.header ], [ %ypt.next, %ntail.body ]
  %tcond = icmp slt i64 %ti, %N
  br i1 %tcond, label %ntail.body, label %exit

ntail.body:
  call void @ukernel_gemv_1x16(ptr %wpt, ptr %x, ptr %ypt, i64 %K)
  %wpt.next = getelementptr float, ptr %wpt, i64 %K
  %ypt.next = getelementptr float, ptr %ypt, i64 1
  %ti.next  = add i64 %ti, 1
  br label %ntail.header

exit:
  ret void
}

define internal ptr @pool_worker(ptr %arg) {
entry:
  %tid = load i64, ptr %arg, align 8
  br label %spin.header

spin.header:
  %local_gen = phi i64 [ 0, %entry ], [ %local_gen, %spin.pause ], [ %g, %run ]
  %g         = load atomic i64, ptr @g_pool_gen acquire, align 64
  %same      = icmp eq i64 %g, %local_gen
  br i1 %same, label %spin.pause, label %check_exit

spin.pause:
  call void @llvm.x86.sse2.pause()
  br label %spin.header

check_exit:
  %quit = icmp slt i64 %g, 0
  br i1 %quit, label %exit, label %run

run:
  %fn  = load ptr, ptr @g_pool_fn, align 8
  %ctx = load ptr, ptr @g_pool_ctx, align 8
  %T   = load i64, ptr @g_pool_nthreads, align 64
  call void %fn(i64 %tid, i64 %T, ptr %ctx)
  %prev = atomicrmw add ptr @g_pool_done, i64 1 release, align 64
  br label %spin.header

exit:
  ret ptr null
}

define void @pool_destroy() {
entry:
  %T      = load i64, ptr @g_pool_nthreads, align 64
  %active = icmp sgt i64 %T, 1
  br i1 %active, label %stop, label %reset

stop:
  store atomic i64 -1, ptr @g_pool_gen release, align 64
  br label %join.header

join.header:
  %j     = phi i64 [ 1, %stop ], [ %j.next, %join.body ]
  %jcond = icmp slt i64 %j, %T
  br i1 %jcond, label %join.body, label %reset

join.body:
  %jp  = getelementptr inbounds [16 x i64], ptr @g_pool_tids, i64 0, i64 %j
  %tid = load i64, ptr %jp, align 8
  call i32 @pthread_join(i64 %tid, ptr null)
  %j.next = add i64 %j, 1
  br label %join.header

reset:
  store atomic i64 0, ptr @g_pool_gen release, align 64
  store i64 0, ptr @g_pool_nthreads, align 64
  ret void
}

define void @pool_init(i64 %nthreads) {
entry:
  %t_lo = icmp slt i64 %nthreads, 1
  %t1   = select i1 %t_lo, i64 1, i64 %nthreads
  %t_hi = icmp sgt i64 %t1, 16
  %T    = select i1 %t_hi, i64 16, i64 %t1
  %cur  = load i64, ptr @g_pool_nthreads, align 64
  %same = icmp eq i64 %cur, %T
  br i1 %same, label %exit, label %reinit

reinit:
  %had = icmp sgt i64 %cur, 1
  br i1 %had, label %do_destroy, label %setup

do_destroy:
  call void @pool_destroy()
  br label %setup

setup:
  store atomic i64 0, ptr @g_pool_gen release, align 64
  store atomic i64 0, ptr @g_pool_done release, align 64
  store i64 %T, ptr @g_pool_nthreads, align 64
  %need_workers = icmp sgt i64 %T, 1
  br i1 %need_workers, label %spawn.header, label %exit

spawn.header:
  %t     = phi i64 [ 1, %setup ], [ %t.next, %spawn.body ]
  %scond = icmp slt i64 %t, %T
  br i1 %scond, label %spawn.body, label %exit

spawn.body:
  %id_p  = getelementptr inbounds [16 x i64], ptr @g_pool_worker_ids, i64 0, i64 %t
  store i64 %t, ptr %id_p, align 8
  %tid_p = getelementptr inbounds [16 x i64], ptr @g_pool_tids, i64 0, i64 %t
  call i32 @pthread_create(ptr %tid_p, ptr null, ptr @pool_worker, ptr %id_p)
  %t.next = add i64 %t, 1
  br label %spawn.header

exit:
  ret void
}

define void @pool_dispatch(ptr %fn, ptr %ctx) {
entry:
  %T     = load i64, ptr @g_pool_nthreads, align 64
  %multi = icmp sgt i64 %T, 1
  br i1 %multi, label %launch, label %single

single:
  call void %fn(i64 0, i64 1, ptr %ctx)
  ret void

launch:
  store ptr %fn,  ptr @g_pool_fn,  align 8
  store ptr %ctx, ptr @g_pool_ctx, align 8
  store atomic i64 0, ptr @g_pool_done monotonic, align 64
  %cur_gen  = load i64, ptr @g_pool_gen, align 64
  %next_gen = add i64 %cur_gen, 1
  store atomic i64 %next_gen, ptr @g_pool_gen release, align 64

  call void %fn(i64 0, i64 %T, ptr %ctx)

  %target = sub i64 %T, 1
  br label %wait.header

wait.header:
  %done     = load atomic i64, ptr @g_pool_done acquire, align 64
  %all_done = icmp eq i64 %done, %target
  br i1 %all_done, label %exit, label %wait.pause

wait.pause:
  call void @llvm.x86.sse2.pause()
  br label %wait.header

exit:
  ret void
}

define internal void @gemv_pool_job(i64 %tid, i64 %T, ptr %ctx) {
entry:
  %p_w = getelementptr inbounds %GemvTask, ptr %ctx, i64 0, i32 0
  %p_x = getelementptr inbounds %GemvTask, ptr %ctx, i64 0, i32 1
  %p_y = getelementptr inbounds %GemvTask, ptr %ctx, i64 0, i32 2
  %p_N = getelementptr inbounds %GemvTask, ptr %ctx, i64 0, i32 3
  %p_K = getelementptr inbounds %GemvTask, ptr %ctx, i64 0, i32 4

  %w = load ptr, ptr %p_w, align 8
  %x = load ptr, ptr %p_x, align 8
  %y = load ptr, ptr %p_y, align 8
  %N = load i64, ptr %p_N, align 8
  %K = load i64, ptr %p_K, align 8

  %tiles     = sdiv i64 %N, 16
  %T_m1      = sub i64 %T, 1
  %tid_p1    = add i64 %tid, 1
  %mul0      = mul i64 %tid, %tiles
  %tile_s    = sdiv i64 %mul0, %T
  %n_start   = shl i64 %tile_s, 4

  %is_last   = icmp eq i64 %tid, %T_m1
  %mul1      = mul i64 %tid_p1, %tiles
  %tile_e    = sdiv i64 %mul1, %T
  %n_end_mid = shl i64 %tile_e, 4
  %n_end     = select i1 %is_last, i64 %N, i64 %n_end_mid
  %n_chunk   = sub i64 %n_end, %n_start

  %w_off = mul i64 %n_start, %K
  %w_t   = getelementptr float, ptr %w, i64 %w_off
  %y_t   = getelementptr float, ptr %y, i64 %n_start

  call void @gemv_single(ptr %w_t, ptr %x, ptr %y_t, i64 %n_chunk, i64 %K)
  ret void
}

define void @gemv_mt(ptr noalias %w, ptr noalias %x, ptr noalias %y,
                     i64 %N, i64 %K, i64 %nthreads) {
entry:
  %n_bad = icmp sle i64 %N, 0
  %k_bad = icmp sle i64 %K, 0
  %bad   = or i1 %n_bad, %k_bad
  br i1 %bad, label %exit, label %check_t

check_t:
  %t_le1 = icmp sle i64 %nthreads, 1
  br i1 %t_le1, label %single, label %ensure_pool

single:
  call void @gemv_single(ptr %w, ptr %x, ptr %y, i64 %N, i64 %K)
  ret void

ensure_pool:
  %cur = load i64, ptr @g_pool_nthreads, align 64
  %ok  = icmp eq i64 %cur, %nthreads
  br i1 %ok, label %dispatch, label %init_pool

init_pool:
  call void @pool_init(i64 %nthreads)
  br label %dispatch

dispatch:
  %ctx = alloca %GemvTask, align 8
  %f0  = getelementptr inbounds %GemvTask, ptr %ctx, i64 0, i32 0
  %f1  = getelementptr inbounds %GemvTask, ptr %ctx, i64 0, i32 1
  %f2  = getelementptr inbounds %GemvTask, ptr %ctx, i64 0, i32 2
  %f3  = getelementptr inbounds %GemvTask, ptr %ctx, i64 0, i32 3
  %f4  = getelementptr inbounds %GemvTask, ptr %ctx, i64 0, i32 4
  store ptr %w, ptr %f0, align 8
  store ptr %x, ptr %f1, align 8
  store ptr %y, ptr %f2, align 8
  store i64 %N, ptr %f3, align 8
  store i64 %K, ptr %f4, align 8
  call void @pool_dispatch(ptr @gemv_pool_job, ptr %ctx)
  br label %exit

exit:
  ret void
}

attributes #0 = { "target-features"="+avx2,+fma" }