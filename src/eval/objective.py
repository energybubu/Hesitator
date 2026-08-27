import json

import tiktoken

from src.eval.io import get_exp_names, get_exp_results


def extract_objective_indicators(
    exp_result: list[dict[str, any]],
) -> dict[str, any]:
    encoding = tiktoken.get_encoding("o200k_harmony")
    total_success = sum(1 for trial in exp_result if trial["success"])
    total_turns = sum(trial["total_turns"] for trial in exp_result)
    avg_turns = total_turns / len(exp_result)
    avg_user_response_len = sum(
        sum(
            len(encoding.encode(msg["user_turn"]["content"]))
            for msg in trial["history"]
            if msg["user_turn"]["content"]
            and isinstance(msg["user_turn"]["content"], str)
        )
        for trial in exp_result
    ) / sum(trial["total_turns"] for trial in exp_result)

    return {
        "total_success": total_success,
        "avg_turns": avg_turns,
        "avg_user_response_len": avg_user_response_len,
    }


if __name__ == "__main__":
    exp_results = get_exp_results()
    exp_names = get_exp_names()
    summary = {
        exp_name: extract_objective_indicators(exp_results[exp_name])
        for exp_name in exp_names
    }
    with open("results/objective_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
