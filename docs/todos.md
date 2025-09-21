# 📝 TODOs

## 1️⃣ Serving

**Current:**

- baseline
- add hydra config
- per run save server, benchmarking config files along with results
- refactor configs folder: `<model>/<backend>/{serve, benchmark}`
- name experiment runs meaningfully

**TODOs:**

- add additional-sampling-params 
- show input token distribution and save in results (mean, std) for analysis.
- add flush_cache option
- add warmpup steps (when kv/prefix caching test)
- support usecases/workload: 
    - multi-turn conversations
    - one where output needs moderation/translation
    - agentic with lots of tool use
    - coding completions
- maybe use uvicorn
- model compilations: pytorch to JAX
- attn: paged, multi-query, sliding-window
- custom kernels: flashattn, flashinfer, marlin, exllama, HF kernel hub
- try speculative decoding
- try disaggregated inference
- try model compression: pruning, distillation, quantization
- find out influence of cuda graphs
- capture gpu utilzation stats, memory, latency and throughput per run 
---

## 2️⃣ Dataset

**Current:**

- dataset from local path or hf
- support for single-instruction and conversations kind of dataset

**TODOs:**

- support for multi-lora
- modality support: images, videos, audio 
- add dataset: random, shared_prefix, structured outputs 
- add apply_chat_template for multi-turn/conversational prompts
- bring your own system prompt or prompt template

---

## 3️⃣ Broadly
- latency-throughtput curve
- add viz dashboard
- traffic patterns and impact: input & output dimensions (mean, std)
- deploy in diff hw: p4d, p5, g6e, g5, inf2