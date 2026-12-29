### My Attempt to run inference for Qwen3.5 0.8B on LLVM IR
For now, I am just optimizing LLM kernels against Intel MKL 
To keep things simple i will be using fp32 with no Quantization

Right now 
i got GeMM and GeMV about 95-100% MKL (on a good day)

Milestones
- [x] GeMM
- [x] GeMV
- [X] DeltaNet Attn Decode
- [X] DeltaNet Attn PreFill
- [ ] Gated Attn Decode
- [ ] Gated Attn Prefill
- [ ] RMSNorm
- [ ] GQA
- [ ] SwiGLU
- [ ] 1D Conv
- [ ] Embedding Lookup

If I can get the Vision part
- [ ] 3D Conv
