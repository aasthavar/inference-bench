
commands:
```bash
conda activate bench && cd inference-bench/

export OPENAI_API_KEY=token-abc123
sh scripts/install_deps.sh

# with vllm
vllm serve --config configs/llama/vllm/serve/baseline.yaml

python src/benchmark_serving.py \
--config-path ../configs/llama/vllm/benchmark \
--config-name instruct_latency.yaml


# with sglang
python scripts/launch_sglang_server.py --config configs/llama/sglang_serve.yaml
python src/benchmark_serving.py --config configs/llama/sglang_benchmark.yaml

# with trtllm
# setup commands in ixigo-prototype/docs/2_build-trtllm-container.md
docker run --rm -it \
  --net host \
  --shm-size=2g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --gpus=all \
  -p 8000:8000 \
  nvcr.io/nvidia/tensorrt-llm/release

huggingface-cli login --token ${HF_TOKEN}
trtllm-serve serve meta-llama/Llama-3.2-1B-Instruct --port 8000

huggingface-cli login --token your_hf_token 
# may need to install flashinfer: 025-09-18 17:53:38,404 - INFO - flashinfer.jit: Prebuilt kernels not found, using JIT backend

export HF_TOKEN=your_hf_token
python scripts/launch_trtllm_server.py --config configs/llama/trtllm_serve.yaml

python src/benchmark_serving.py --config configs/llama/trtllm_benchmark.yaml

python scripts/stop_trtllm_server.py

```

hit endpoint:
```bash
curl http://localhost:8000/v1/completions \
-H "Authorization: Bearer token-abc123" \
-H "Content-Type: application/json" \
-d '{
        "model": "meta-llama/Llama-3.2-1B-Instruct",
        "prompt": "The new movie that got Oscar this year",
        "max_tokens": 5
    }'| jq
```
# Notes

benchmarking script: add warmup, requests-queue, 

So the workflow becomes:
- Pick backend + optimization configuration.
- Start a fresh server.
- Run all desired concurrency × request-rate combinations against this server.
- Stop server.
- Repeat for next backend/optimization.

Benchmarking multiple concurrency × request_rate combinations:

for backend+gpu+optimization:
    start server
    for max_concurrency in CONCURRENCY_LIST:
        for request_rate in REQUEST_RATE_LIST:
            run benchmark
    stop server


Recommended workflow:

clean structure for benchmarking tool:
- Single --config per run
- Server spawn/stop integrated
- Iterates over concurrency × request-rate internally
- Generates properly named result CSVs

This will be fully reproducible and backend-agnostic.

sglang features:
- radixAttention for prefix caching, 
- zero-overhead CPU scheduler, 
- prefill-decode disaggregation, 
- speculative decoding, 
- continuous batching, 
- paged attention, 
- tensor/pipeline/expert/data parallelism, 
- structured outputs, 
- chunked prefill, 
- quantization (FP4/FP8/INT4/AWQ/GPTQ), and 
- multi-lora batching


server arguments used in the command line to configure the behavior and performance of the language model server during deployment.


optimizations:
- attention backends: triton, flashinfer, fa3, trtllm mla (optimized for B200)
- increase throughput: batching, high token usage
- reduce latency: prefill-decode disaggregation, speculative decoding, continuous batching
- increase hardware utilization: radixAttention for prefix caching, zero-overhead CPU scheduler
- faster engine startup: --cuda-graph-max-bs, --max-running-requests, --mem-fraction-static
- memory optimization: 
    - increase kv caching, 
    - --mem-fraction-static, 
    - during decoding: max-running-requests, during prefill: chunked-prefill-size
    - quantization: offline and online, FP4/FP8/INT4/AWQ/GPTQ
- parallelism: tensor/pipeline/expert/data, --cuda-graph-max-bs
- not optimization: structured outputs, multi-lora batching



metrics:
- request throughput (req/s)
- Input token throughput (tok/s)
- Output token throughput (tok/s)
- Total token throughput (tok/s)
- Concurrency: aggregate time of all requests divided by wall time
- End-to-End Latency (ms): mean/median/std/p99 per-request total latency
- Time to First Token (TTFT, ms): mean/median/std/p99 for streaming mode
- Inter-Token Latency (ITL, ms): mean/median/std/p95/p99/max between tokens
- TPOT (ms): Token processing time after first token, i.e., (latency - ttft)/(tokens-1)
- Accept length (sglang-only, if available): speculative decoding accept length


tensorrtllm runtime optimizations:
- cuda graphs
- overlap scheduler
- speculative decoding


prepare dataset: https://nvidia.github.io/TensorRT-LLM/developer-guide/perf-analysis.html
# Prepare dataset for the benchmark
python3 benchmarks/cpp/prepare_dataset.py \
    --tokenizer=${MODEL_PATH} \
    --stdout token-norm-dist --num-requests=${NUM_SAMPLES} \
    --input-mean=1000 --output-mean=1000 --input-stdev=0 --output-stdev=0 > /tmp/dataset.txt



```bash
configs/
 └── llama/
     └── vllm/
         ├── serve/
         │   ├── baseline.yaml
         │   ├── tp_2.yaml
         │   ├── tp_4.yaml
         │   ├── batching_128.yaml
         │   ├── long_seq.yaml
         │   └── high_mem.yaml
         └── benchmark/
             ├── instruct_throughput.yaml
             ├── instruct_latency.yaml
             ├── chat_latency.yaml
             └── mixed_load.yaml

```

# Thoughts
benchmarking capabiliteis:
- diversity of workloads: chatbot, coding, doc processing
- sweep mode -> find best throughput/latency for a given backend+gpu+optimization
- 

tasks:
- add trtllm serving backedn
- add bring your own dataset: support for diverse workloads + prompt setup
- add goodput metric: improve benchmarking sript
    - inspiration: https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/serve/scripts/benchmark_serving.py
- 
- deploy in hardware: L40S, A100, A10G, H100
- work on optimizations
    - backend-specific + general
    - demonstrate: top models in SLM for latency-sensitive usecase



References:
- serving file:
    - https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/serve/scripts/benchmark_serving.py
    - https://github.com/vllm-project/vllm/blob/200bbf92e8861e2458a6f90bca73f40cc3b1ad1f/benchmarks/benchmark_serving.py
    - https://github.com/sgl-project/sglang/blob/8321f8e45e07a8539935145d1c76373e457ddc89/python/sglang/bench_serving.py#L653
