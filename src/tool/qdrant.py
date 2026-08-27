from qdrant_client import QdrantClient, models

from src.var import QDRANT_SERVER, QDRANT_TIMEOUT

client = QdrantClient(url=QDRANT_SERVER, timeout=QDRANT_TIMEOUT)


def retrieve_by_category_path(
    domain: str,
    model: str,
    query_vector: list[float],
    valid_subcategories: list[str],
    limit: int,
) -> list[int]:
    """Retrieve points under subtrees and return list of item IDs."""

    collection_name = f"{domain}-{model.split('/')[-1]}"

    points = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="leaf_category",
                    match=models.MatchAny(any=valid_subcategories),
                )
            ]
        ),
        limit=limit,
    )
    return [point.id for point in points.points]
