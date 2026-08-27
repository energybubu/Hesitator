from src.tool.api_calls import EmbeddingClient
from src.tool.qdrant import retrieve_by_category_path
from src.util import make_prompt


class Retriever:
    def __init__(
        self,
        domain: str,
        model: str,
        retrieve_limit: int,
        embedding_client: EmbeddingClient,
    ) -> None:
        self.name = "Retriever"
        self.domain = domain
        self.model = model
        self.retrieve_limit = retrieve_limit
        self.embedding_client = embedding_client

    def retrieve_by_query(
        self,
        query: str,
        valid_subcategories: list[str],
    ) -> list[str]:
        query_embedding = self.embedding_client.get_embedding([query])[0]

        retrieved_item_ids = retrieve_by_category_path(
            domain=self.domain,
            model=self.model,
            query_vector=query_embedding,
            valid_subcategories=valid_subcategories,
            limit=self.retrieve_limit,
        )
        return retrieved_item_ids

    def retrieve_by_item(
        self,
        item: dict[str, any],
        valid_subcategories: list[str],
    ) -> list[int]:
        item_text = make_prompt(item)
        item_embedding = self.embedding_client.get_embedding([item_text])[0]
        retrieved_item_ids = retrieve_by_category_path(
            domain=self.domain,
            model=self.model,
            query_vector=item_embedding,
            valid_subcategories=valid_subcategories,
            limit=self.retrieve_limit,
        )

        return retrieved_item_ids
