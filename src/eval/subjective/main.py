import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, List, Tuple

from src.eval.io import save_summary_to_json
from src.eval.subjective.prompt import (
    PAIRWISE_COMPARISON_SYS,
    PAIRWISE_COMPARISON_USER,
    subjective_parser,
)
from src.eval.util import extract_dialogue_history, format_dialogue_history
from src.tool.api_calls import LLMClient
from src.var import PRICED_CHAT_MODEL, ModelConfig, ServerConfig
from tqdm import tqdm

METRICS = [
    "naturalness",
    "clarity",
    "adaptability",
    "relevance",
    "realism",
]


def process_single_pair(
    dialogue_a: List[dict],
    dialogue_b: List[dict],
    llm: LLMClient,
) -> Tuple[dict[str, str], dict | None]:
    """Compare one pair of dialogues across all six subjective metrics.

    Returns:
        winners: dict mapping each metric name to "A", "B", or "Tie"
        analysis_dict: raw parsed response as dict (or None on failure)
    """
    dialogue_a_fmt = format_dialogue_history(dialogue_a, include_internal=False)
    dialogue_b_fmt = format_dialogue_history(dialogue_b, include_internal=False)

    system_message = PAIRWISE_COMPARISON_SYS.format(
        format_instructions=subjective_parser.get_format_instructions()
    )
    messages = [
        {"role": "system", "content": system_message},
        {
            "role": "user",
            "content": PAIRWISE_COMPARISON_USER.format(
                dialogue_a=dialogue_a_fmt,
                dialogue_b=dialogue_b_fmt,
            ),
        },
    ]

    response = llm.generate(messages, temperature=0.0)

    winners: dict[str, str] = {m: "Tie" for m in METRICS}
    analysis_dict = None
    for _ in range(3):
        try:
            analysis = subjective_parser.parse(response)
            analysis_dict = analysis.model_dump()
            winners = {m: analysis_dict[m]["winner"] for m in METRICS}
            break
        except Exception as e:
            print(f"Parse failed: {e}. Retrying...")

    return winners, analysis_dict


def get_subjective_results(
    test_file_a: str,
    test_file_b: str,
    chat_api_base_url: str = "<your-server>:8001",
    priced_chat_model: str = PRICED_CHAT_MODEL,
) -> dict[str, Any]:
    """Run pairwise subjective evaluation between two experiment files.

    Each dialogue at index *i* in file A is compared against index *i* in file B.
    """
    llm = LLMClient(
        ServerConfig(
            model=ModelConfig(priced_chat_model=priced_chat_model),
            chat_api_base_url=chat_api_base_url,
        ),
        use_host=True,
    )

    # Load experiment results
    with open(test_file_a, "r") as f:
        exp_a = json.load(f)
    with open(test_file_b, "r") as f:
        exp_b = json.load(f)

    dialogues_a = extract_dialogue_history(exp_a["results"], include_internal=False)
    dialogues_b = extract_dialogue_history(exp_b["results"], include_internal=False)

    assert len(dialogues_a) == len(dialogues_b), (
        f"Dialogue count mismatch: file A has {len(dialogues_a)}, "
        f"file B has {len(dialogues_b)}"
    )

    n = len(dialogues_a)
    score_summary: dict[str, Any] = {
        "test_file_a": test_file_a,
        "test_file_b": test_file_b,
        "num_dialogues": n,
        "winners": [],  # list of per-pair winner dicts
        "resps": [],  # list of full parsed responses
    }

    with ThreadPoolExecutor(max_workers=10) as executor:
        future_to_idx = {
            executor.submit(process_single_pair, dialogues_a[i], dialogues_b[i], llm): i
            for i in range(n)
        }

        results: list[Tuple[dict, dict | None] | None] = [None] * n
        with tqdm(total=n, desc="Subjective eval") as pbar:
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    winners, analysis_dict = future.result()
                    results[idx] = (winners, analysis_dict)
                except Exception as e:
                    print(f"Error processing pair {idx}: {e}")
                    results[idx] = ({m: "Tie" for m in METRICS}, None)
                pbar.update(1)

    # Collect results in order
    for winners, analysis_dict in results:
        score_summary["winners"].append(winners)
        score_summary["resps"].append(analysis_dict)

    # Compute aggregate win-rates for convenience
    agg: dict[str, dict[str, int]] = {m: {"A": 0, "B": 0, "Tie": 0} for m in METRICS}
    for w in score_summary["winners"]:
        for m in METRICS:
            agg[m][w[m]] += 1
    score_summary["aggregate"] = agg

    return score_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pairwise subjective evaluation of two experiment result files"
    )
    parser.add_argument(
        "--test_file_a",
        type=str,
        required=True,
        help="Path to the first experiment result JSON file (Dialogue A)",
    )
    parser.add_argument(
        "--test_file_b",
        type=str,
        required=True,
        help="Path to the second experiment result JSON file (Dialogue B)",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="results/subjective_summary.json",
        help="Path to save the output JSON file",
    )
    parser.add_argument(
        "--chat_api_base_url",
        type=str,
        default="<your-server>:8001",
        help="Base URL for the chat API server",
    )
    parser.add_argument(
        "--priced_chat_model",
        type=str,
        default=PRICED_CHAT_MODEL,
        help="Priced chat model name for the evaluator LLM",
    )
    args = parser.parse_args()

    score_summary = get_subjective_results(
        test_file_a=args.test_file_a,
        test_file_b=args.test_file_b,
        chat_api_base_url=args.chat_api_base_url,
        priced_chat_model=args.priced_chat_model,
    )
    save_summary_to_json(score_summary, save_path=args.output_path)
    print(f"Results saved to {args.output_path}")
    print("Aggregate win counts:")
    for m in METRICS:
        counts = score_summary["aggregate"][m]
        print(f"  {m}: A={counts['A']}  B={counts['B']}  Tie={counts['Tie']}")
