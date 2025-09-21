## Inference Optimizations

This document summarizes backend-specific and general optimization techniques for LLM inference.
These settings can be configured in `configs/{backend}/serve/*.yaml`.

---

### 🟦 General Optimization Strategies

#### Latency Reduction

* **Prefill–Decode Disaggregation** → decouple prefill stage from token-by-token decode.
* **Speculative Decoding** → generate candidate tokens in parallel, accept/reject.
* **Continuous Batching** → dynamically merge incoming requests.
* **Chunked Prefill** → break long prompts into smaller chunks to reduce memory stalls.

#### Throughput Increase

* **Batching** → larger batch size improves GPU utilization.
* **High token usage workloads** (doc summarization, QA) amplify throughput benefits.
* **Overlap Scheduling** → overlap compute and memory transfers.

#### Memory Efficiency

* **KV Cache Optimizations**

  * Sliding-window attention
  * KV cache compression/quantization
  * `--mem-fraction-static` for pre-allocation
* **Quantization**

  * FP4/FP8
  * INT4 / GPTQ / AWQ
  * Per-channel scaling
* **Paged Attention** → avoids fragmentation in long context workloads.

#### Parallelism

* **Tensor parallelism (TP)** → shard weights across GPUs.
* **Pipeline parallelism (PP)** → split model layers across GPUs.
* **Expert/Data parallelism (EP/DP)** → scale to multi-node setups.
* **CUDA Graphs** → reduce launch overhead for steady workloads.

---

### 🟨 Backend-Specific Features

#### vLLM

* **PagedAttention** for efficient KV cache management.
* **Continuous batching** with low scheduler overhead.
* **Tensor parallelism** (via `--tensor-parallel-size`).
* **Speculative decoding** (`--speculative-model`).
* **Quantization support** (AWQ, GPTQ, bitsandbytes).

---

#### sglang

* **RadixAttention** → efficient prefix caching.
* **Zero-overhead CPU Scheduler**.
* **Prefill–Decode Disaggregation**.
* **Speculative Decoding** with accept length metrics.
* **Continuous Batching**.
* **Quantization**: FP4, FP8, INT4, AWQ, GPTQ.
* **Parallelism**: tensor, pipeline, expert, data.
* **Structured Outputs** (regex/tree constraints).
* **Multi-LoRA batching**.

---

#### TensorRT-LLM

* **CUDA Graphs** → fast engine startup, reduced launch latency.
* **Overlap Scheduler** → maximize GPU utilization.
* **Speculative Decoding** (TRT-optimized kernels).
* **Quantization**: INT8, FP8, GPTQ, AWQ.
* **Engine building optimizations**:

  * `--cuda-graph-max-bs` (batch size for CUDA Graph capture)
  * `--max-running-requests` (prefill/decoding separation)
  * Memory pool tuning (`--mem-fraction-static`).

---

### 🟩 Recommended Config Patterns

* **Latency-critical workloads (chatbots, interactive apps)**

  * Small/medium LLMs
  * Speculative decoding + continuous batching
  * Enable CUDA Graphs

* **Throughput-critical workloads (document processing, batch jobs)**

  * Large batch sizes + long sequences
  * Quantization for reduced memory pressure
  * Overlap scheduler enabled

* **Agentic use cases (multi-turn planning, tool-use)**

  * Sliding window attention for long contexts
  * Efficient KV cache eviction
  * Lower TTFT prioritized over max throughput

---

### 🔗 References

* [vLLM Docs](https://docs.vllm.ai)
* [sglang Docs](https://github.com/sgl-project/sglang)
* [TensorRT-LLM Guide](https://nvidia.github.io/TensorRT-LLM)
* [Speculative Decoding (DeepMind)](https://arxiv.org/abs/2302.01318)
* [PagedAttention (vLLM)](https://arxiv.org/abs/2309.06180)
