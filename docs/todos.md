# 📝 TODOs

## 1️⃣ Serving

**Current:**

- baseline
- add hydra config
- per run save server, benchmarking config files along with results
- refactor configs folder: `<model>/<backend>/{serve, benchmark}`
- name experiment runs meaningfully

**TODOs:**

- capture gpu utilzation stats, memory, latency and throughput per run 
- add additional-sampling-params 
- capture input token distribution and save in results (mean, std) for analysis.
- add flush_cache option
- add warmpup steps
- add apply_chat_template for multi-turn/conversational prompts
- add prompt template 
- add dataset: random, shared_prefix 
- maybe use uvicorn

---

## 2️⃣ Dataset

**Current:**

- dataset from local path or hf
- support for single-instruction and conversations kind of dataset

**TODOs:**
- support multi-turn conversation kind of workload 
- support for multi-lora
- modality support: images, videos, audio 
- add random dataset for stress testing/synthetic eval.
- bring your own system prompt