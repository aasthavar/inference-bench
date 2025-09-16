
conda activate bench

sh scripts/install_deps.sh





vllm serve --config configs/llama/vllm_serve.yaml

export OPENAI_API_KEY=token-abc123
python src/benchmark_serving.py --config configs/llama/vllm_benchmark.yaml