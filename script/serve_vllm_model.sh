EMB_MODEL_NAME=Qwen/Qwen3-Embedding-0.6B
CHAT_MODEL_NAME=openai/gpt-oss-20b

# Trap to kill background processes on script termination
trap "trap - SIGTERM && kill -- -$$" SIGINT SIGTERM

CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3-Embedding-0.6B \
    --task embedding \
    --port 8000 \
    --gpu-memory-utilization 0.9 \
    --max-model-len 8192 \
    --api-key <your-api-key> &

CUDA_VISIBLE_DEVICES=1 vllm serve openai/gpt-oss-20b \
    --port 8001 \
    --gpu-memory-utilization 0.9 \
    --api-key <your-api-key> \
    --async-scheduling & 

wait