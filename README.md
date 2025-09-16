
conda activate bench

sh scripts/install_deps.sh





vllm serve --config configs/llama/vllm_serve.yaml

export OPENAI_API_KEY=token-abc123
python src/benchmark_serving.py --config configs/llama/vllm_benchmark.yaml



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
