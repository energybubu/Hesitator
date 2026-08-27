from datasets import load_dataset
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.models import Distance, VectorParams
from tqdm import tqdm
from transformers import HfArgumentParser
from vllm import LLM

from src.build_vector_db.arguments import EmbedArguments


def get_gpu_memory_utilization():
    """
    Returns the fraction (0-1) of available GPU memory that can be used for vLLM's --gpu-memory-utilization.
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    free_memory, total_memory = torch.cuda.mem_get_info()
    return free_memory / total_memory


def embed_and_save(
    args,
    llm,
    dataset,
):
    domain = args.domain
    collection_name = args.collection_name
    client = QdrantClient(url=args.qdrant_server, timeout=args.qdrant_timeout)

    if not client.collection_exists(collection_name=collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=args.emb_dim, distance=Distance.COSINE),
            # Init with speed-optimized settings.
            hnsw_config=models.HnswConfigDiff(
                m=0,
            ),
            optimizers_config=models.OptimizersConfigDiff(
                indexing_threshold=0,
            ),
            shard_number=2,
        )

    total = len(dataset)
    for i in tqdm(
        range(0, total, args.emb_batch_size), desc="Processing batches", ncols=100
    ):
        batch_data = dataset[i : i + args.emb_batch_size]
        batch_prompts = [
            f"{title}\n{'\n'.join(cats)}\n{'\n'.join(desc)}"
            for title, cats, desc in zip(
                batch_data["title"], batch_data["categories"], batch_data["description"]
            )
        ]

        # Get embeddings
        batch_outputs = llm.embed(
            batch_prompts, truncate_prompt_tokens=args.max_emb_tokens
        )

        # Pre-build all points for this batch once
        points = [
            models.PointStruct(
                id=i + j,
                payload={
                    "parent_asin": batch_data["parent_asin"][j],
                    "leaf_category": batch_data["categories"][j][-1]
                    if len(batch_data["categories"][j])
                    else domain,
                },
                vector=batch_outputs[j].outputs.embedding,
            )
            for j in range(len(batch_outputs))
        ]

        # Upload in chunks
        for j in tqdm(
            range(0, len(points), args.upload_batch_size), desc="Uploading points..."
        ):
            sub_points = points[j : j + args.upload_batch_size]
            client.upload_points(
                collection_name=collection_name,
                points=sub_points,
                parallel=args.upload_worker_num,
                max_retries=3,
            )

    print("Modify collection settings back.")
    client.update_collection(
        collection_name=collection_name,
        hnsw_config=models.HnswConfigDiff(
            m=16,
        ),
        optimizer_config=models.OptimizersConfigDiff(indexing_threshold=20000),
    )


def main(args):
    llm = LLM(
        model=args.emb_model_name,
        runner="pooling",
        trust_remote_code=True,
        gpu_memory_utilization=get_gpu_memory_utilization() * 0.9,
        max_model_len=args.max_emb_tokens,
        max_num_batched_tokens=args.max_emb_tokens,
    )

    dataset = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023",
        f"raw_meta_{args.domain}",
        trust_remote_code=True,
        # download_mode="force_redownload",
    )["full"]

    filtered_dataset = dataset.filter(
        lambda x: x["price"] != "None"
        and x["title"] != "None"
        # CSales also filters out items with empty features
        # and len(x["features"])
        and len(x["description"])
        and len(x["categories"]),
        num_proc=8,
    )

    embed_and_save(
        args=args,
        llm=llm,
        dataset=filtered_dataset,
    )


if __name__ == "__main__":
    # Parse arguments
    parser = HfArgumentParser(EmbedArguments)
    args = parser.parse_args_into_dataclasses()[0]
    main(args)
