### My Attempt to run inference for Qwen3.5 0.8B on LLVM IR
For now, I am just optimizing LLVM BLAS kernels against Intel MKL 
To keep things simple i will be using fp32 with no Quantization

Right now 
i got GeMM and GeMV about 95-100% MKL (on a good day)

Milestones
- [x] GeMM
- [x] GeMV
- [X] DeltaNet Attn Decode
- [X] DeltaNet Attn PreFill
- [X] Gated Attn Decode
- [X] Gated Attn Prefill
- [X] RMSNorm
- [X] GQA
- [X] SwiGLU
- [X] 1D Conv
- [X] Embedding Lookup

The original target is have to no libc with static runtime
I recommend use a Qwen3.5-0.8B-f32-GGUF from Huggingface 

If I can get the Vision part
- [ ] 3D Conv
