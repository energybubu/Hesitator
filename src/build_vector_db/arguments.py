from dataclasses import dataclass


@dataclass
class EmbedArguments:
    qdrant_timeout: int = 600
    emb_dim: int = 1024
    max_emb_tokens: int = 8192 * 4

    upload_worker_num: int = 8
    emb_batch_size: int = 1000000
    upload_batch_size: int = 200000

    domain: str = "Electronics"
    qdrant_server: str = "<your-server>:6333/"

    emb_model_name: str = "Qwen/Qwen3-Embedding-0.6B"

    @property
    def collection_name(self) -> str:
        return f"{self.domain}-{self.emb_model_name.split('/')[-1]}"
