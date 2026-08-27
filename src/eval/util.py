def extract_dialogue_history(
    exp_result: list[dict[str, any]], include_internal: bool = False
) -> list[list[dict[str, str]]]:
    dialogue_history = []
    for dialogue in exp_result:
        messages = []
        for turn in dialogue["history"]:
            if turn["sales_turn"]:
                assistant_message = turn.get("sales_turn", {}).get("content", "")
                messages.append({"role": "assistant", "content": assistant_message})
            if turn["user_turn"]:
                if include_internal and "decision" in turn["user_turn"]:
                    messages.append(
                        {
                            "role": "user_internel",
                            "content": turn["user_turn"]["decision"],
                        }
                    )
                elif include_internal and "ratings" in turn["user_turn"]:
                    messages.append(
                        {
                            "role": "user_internel",
                            "content": str(turn["user_turn"]["ratings"]),
                        }
                    )
                user_message = turn.get("user_turn", {}).get("content", "")
                messages.append({"role": "user", "content": user_message})
        dialogue_history.append(messages)
    return dialogue_history


def format_dialogue_history(
    dialogue_history: list[dict[str, str]], include_internal: bool = False
) -> str:
    """Format the conversation history as a readable string."""
    lines = []
    i = -1
    for turn in dialogue_history:
        role = turn.get("role", "")
        content = turn.get("content", "")
        if role == "user":
            i += 1
            lines.append(f"**Turn {i + 1}:**")
            lines.append(f"**User:** {content}")
        elif role == "assistant":
            lines.append(f"**Assistant:** {content}")
        elif include_internal and role == "user_internel":
            lines.append(f"**User Internal:** {content}")
        else:
            lines.append(f"**{role.capitalize()}**: {content}")
    return "\n".join(lines)
