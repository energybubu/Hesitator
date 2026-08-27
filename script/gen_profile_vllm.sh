GEN_PROFILE_MODEL_NAME=openai/gpt-oss-20b

CUDA_VISIBLE_DEVICES=1 vllm serve $GEN_PROFILE_MODEL_NAME \
    --port 8007 \
    --gpu-memory-utilization 0.8 