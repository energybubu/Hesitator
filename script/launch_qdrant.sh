# Directory holding the Qdrant storage volume. Defaults to the current directory.
SRC="${SRC:-$(pwd)}"
# Qdrant is launched below on localhost, so point the embedder at it.
QDRANT_SERVER="${QDRANT_SERVER:-http://127.0.0.1:6333/}"

docker run -d --name qdrant \
    -p 6333:6333 -p 6334:6334 \
    -v "${SRC}/qdrant_db:/qdrant/storage/z" \
    qdrant/qdrant

python -m \
    src.build_vector_db.embed_and_save \
    --qdrant_server "${QDRANT_SERVER}" \
    --emb_batch_size 500000 \
    --upload_batch_size 200000 \
    --max_emb_tokens 32768 \
    --domain Electronics \
    --emb_dim 1024 \
    --emb_model_name "Qwen/Qwen3-Embedding-0.6B"
