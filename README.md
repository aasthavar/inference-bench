
commands:
```bash
conda activate bench


sh scripts/install_deps.sh

# with vllm
vllm serve --config configs/llama/vllm_serve.yaml
python src/benchmark_serving.py --config configs/llama/vllm_benchmark.yaml

# with sglang
python scripts/launch_sglang_server.py --config configs/llama/sglang_serve.yaml
python src/benchmark_serving.py --config configs/llama/sglang_benchmark.yaml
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
Notes:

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




    Request throughput (req/s)

    Input token throughput (tok/s)

    Output token throughput (tok/s)

    Total token throughput (tok/s)

    Concurrency: aggregate time of all requests divided by wall time

    End-to-End Latency (ms): mean/median/std/p99 per-request total latency

    Time to First Token (TTFT, ms): mean/median/std/p99 for streaming mode

    Inter-Token Latency (ITL, ms): mean/median/std/p95/p99/max between tokens

    TPOT (ms): Token processing time after first token, i.e., (latency - ttft)/(tokens-1)

    Accept length (sglang-only, if available): speculative decoding accept length

