## ⚡ Benchmarking Enhancements (Planned / Experimental)

### Warmup

* Run a short warmup phase before benchmarking.
* Helps stabilize GPU clocks, caches, and allocator before measuring latency.
* Config idea:

  ```yaml
  warmup:
    num_requests: 50
    random_prompts: true
  ```

### Requests Queue

* Maintain a synthetic queue to simulate real workloads.
* Useful for stress tests (bursty traffic, backpressure).
* Config idea:

  ```yaml
  queue:
    max_size: 500
    scheduling: FIFO  # or priority
  ```

### Goodput Metric

* Inspired by NVIDIA’s [benchmark\_serving.py](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/serve/scripts/benchmark_serving.py).
* Measure **useful tokens/sec** (excluding padding, rejected speculative tokens).
* Formula:

  ```
  goodput = (accepted_tokens) / (wall_time)
  ```

---

## 🔬 Advanced Optimizations

### Prefill / Decode Separation

* Run long-context prefills as separate jobs.
* Avoids head-of-line blocking when decoding short prompts.

### Bursty Workloads

* Simulate **burst factor** in request rates.
* Example:

  ```yaml
  benchmark:
    request_rate: 20
    burstiness: 1.5   # multiplier on Poisson arrivals
  ```

### Dataset Preparation

* Use NVIDIA’s dataset generation tool:

  ```bash
  python3 benchmarks/cpp/prepare_dataset.py \
    --tokenizer=${MODEL_PATH} \
    --stdout token-norm-dist \
    --num-requests=1000 \
    --input-mean=1000 --output-mean=1000 \
    --input-stdev=0 --output-stdev=0 > /tmp/dataset.txt
  ```
* Can simulate workloads:

  * Short-form chat (50–200 tokens)
  * Doc summarization (2k–4k tokens)
  * Coding completion (300–800 tokens, high concurrency)

---

## 📊 Benchmarking Workflow (Best Practice)

```text
for backend+gpu+optimization:
    start server
    for concurrency in CONCURRENCY_LIST:
        for request_rate in REQUEST_RATE_LIST:
            run benchmark
    stop server
```

Recommended:

* Single `--config` per run
* Server spawn/stop **integrated**
* Internal sweep over concurrency × request rate
* Generate CSV + plots → reproducible across backends

---

## 🧪 Experimental Features to Track

* **FlashInfer kernels** (JIT vs prebuilt).
* **Hybrid decoding** (mix speculative + beam search).
* **Cross-backend profiling hooks** (vLLM ↔ TRT-LLM ↔ sglang).
* **Multi-tenant workloads** (simulate 2–3 different prompt distributions on same GPU).
