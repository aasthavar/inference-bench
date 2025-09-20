MODEL=llama
BACKEND=vllm

for SERVE in configs/$MODEL/$BACKEND/serve/*.yaml; do
  for BENCH in configs/$MODEL/$BACKEND/benchmark/*.yaml; do
    echo "Running: $SERVE + $BENCH"
    vllm serve --config $SERVE &
    SERVER_PID=$!
    sleep 10
    python src/benchmark_serving.py --config $BENCH
    kill $SERVER_PID
  done
done
