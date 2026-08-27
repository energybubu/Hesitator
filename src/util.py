import tiktoken


def format_dialogue_history(
    dialogue_history: list[dict[str, str]],
) -> str:
    """Format the conversation history as a readable string."""
    lines = []
    for turn in dialogue_history:
        role = turn.get("role", "")
        content = turn.get("content", "")
        if role == "user":
            lines.append(f"**Customer:** {content}")
        elif role == "assistant":
            lines.append(f"**Sales:** {content}")
        else:
            lines.append(f"**{role.capitalize()}**: {content}")
    return "\n".join(lines)


def make_prompt(item):
    """Create item description for embedding."""
    return f"{item['title']}\n{'\n'.join(item['categories'])}\n{'\n'.join(item['description'])}"


def truncate_text(
    texts: list[str], max_tokens: int = 32768, safety_margin: int = 100
) -> list[str]:
    """
    Truncate list of texts to fit within Qwen3-Embedding-0.6B token limit.

    Args:
        texts: List of texts to truncate
        max_tokens: Maximum token limit (default: 32768)
        safety_margin: Safety margin to account for token counting variations (default: 100)

    Returns:
        List of truncated texts that fit within the token limit
    """
    # Use cl100k_base encoding (GPT-4 tokenizer) as approximation
    # Qwen models use similar tokenization

    encoding = tiktoken.get_encoding("cl100k_base")

    truncated_texts = []
    effective_limit = max_tokens - safety_margin

    for text in texts:
        tokens = encoding.encode(text)

        # Check if truncation is needed
        if len(tokens) <= effective_limit:
            truncated_texts.append(text)
        else:
            # Truncate tokens
            truncated_tokens = tokens[:effective_limit]
            # Decode back to text
            truncated_text = encoding.decode(truncated_tokens)
            truncated_texts.append(truncated_text)

    return truncated_texts


def filter_item_information(items: list[dict[str, any]]) -> list[dict[str, any]]:
    """Filter item information to include only relevant fields."""
    return [
        {
            "main_category": item.get("main_category", ""),
            "title": item.get("title", ""),
            "average_rating": item.get("average_rating", 0.0),
            "rating_number": item.get("rating_number", 0),
            "features": item.get("features", []),
            "description": item.get("description", []),
            "price": item.get("price", 0.0),
            "store": item.get("store", ""),
            "categories": item.get("categories", []),
            "details": item.get("details", {}),
            "parent_asin": item.get("parent_asin", ""),
        }
        for item in items
    ]
