import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, List, Literal, Tuple

from langchain_core.output_parsers import (
    PydanticOutputParser,
)
from pydantic import BaseModel, Field
from tqdm import tqdm

from src.data import synthesize_user_profile
from src.eval.io import (
    aggregate_final_believability,
    save_summary_to_json,
)
from src.eval.util import extract_dialogue_history, format_dialogue_history
from src.tool.api_calls import LLMClient
from src.var import PRICED_CHAT_MODEL, ModelConfig, ServerConfig


# Define Pydantic models for structured output
class TurnAnalysis(BaseModel):
    """Analysis of a single dialogue turn."""

    turn: int = Field(description="The turn number in the dialogue")
    hallucinate: List[str] = Field(
        description="Information that cannot be found in or contradicts the user profile or previous dialogues"
    )
    referenced: List[
        Tuple[
            str,
            Literal[
                "User Profile",
                "User Messages",
                "Assistant Messages",
                "User Internal",
            ],
        ]
    ] = Field(
        description="Information verified from the user profile or previous dialogues, with source"
    )


class HallucinationAnalysis(BaseModel):
    """Complete hallucination analysis for all dialogue turns."""

    turns: List[TurnAnalysis] = Field(
        description="Analysis for each turn in the dialogue"
    )


# Initialize Pydantic output parser
pydantic_parser = PydanticOutputParser(pydantic_object=HallucinationAnalysis)

FIND_HALLUCINATE_RATIO_SYS = """Task: Identify Hallucinated vs Referenced Information in User Agent Utterances

You will be given:
1. A user profile containing factual information about the user
2. A dialogue with multiple turns from a user agent and a sales assistant

Instructions:
For each User turn:

- Extract ALL occurrences of each preference, item attribute, and shopping-related name entity when the user agent is clarifying, requesting, or providing information. Focus only on specific and concrete information. Ignore user ratings and generic phrases.
- Classify each piece of information as:
  - "referenced": Can be inferred from the user profile or from previous dialoguess (including both user messages, user internal, and assistant messages)
    - Include the source of reference as either "User Profile", "User Messages", "User Internal", or "Assistant Messages"
  - "hallucinate": Cannot be inferred from or contradicts the user profile or previous dialogues
- List information in shortest form possible (e.g., just the entity name or attribute value)
- Do not miss any shopping-related information

{format_instructions}
"""

FIND_HALLUCINATE_RATIO_USER = """**User Profile:**
{user_profile}

**Dialogue:**
{dialogue}"""


def parse_hallucinate_ratio(analysis: HallucinationAnalysis) -> float:
    """Calculate hallucination ratio from parsed analysis."""
    total_hallucinate = 0
    total_info = 0

    for turn in analysis.turns:
        total_hallucinate += len(turn.hallucinate)
        total_info += len(turn.hallucinate) + len(turn.referenced)

    if total_info == 0:
        return 0.0
    return total_hallucinate / total_info


def process_single_dialogue(
    user_profile: str, dialogue: List, llm: LLMClient
) -> Tuple[float, float, dict]:
    """Process a single dialogue and return hallucinate ratio, role accuracy, and analysis."""
    dialogue_formatted = format_dialogue_history(dialogue, include_internal=True)

    system_message = FIND_HALLUCINATE_RATIO_SYS.format(
        format_instructions=pydantic_parser.get_format_instructions()
    )
    messages = [
        {"role": "system", "content": system_message},
        {
            "role": "user",
            "content": FIND_HALLUCINATE_RATIO_USER.format(
                user_profile=user_profile,
                dialogue=dialogue_formatted,
            ),
        },
    ]
    # from pprint import pprint

    # pprint(messages)
    # exit()
    response = llm.generate(messages, temperature=0.0)

    hallucinate_ratio = 0.0
    analysis_dict = None
    for _ in range(3):
        try:
            analysis = pydantic_parser.parse(response)
            hallucinate_ratio = parse_hallucinate_ratio(analysis)
            analysis_dict = analysis.model_dump()
            break
        except Exception as e:
            print(f"Initial parse failed: {e}. Attempting retry...")

    return hallucinate_ratio, analysis_dict


def get_believability_results(
    chat_api_base_url: str = "<your-server>:8001",
    test_file: str = None,
    priced_chat_model: str = PRICED_CHAT_MODEL,
) -> dict[str, Any]:
    """Evaluate believability metrics across experiment results."""
    # Initialize LLM client with provided URL
    print(priced_chat_model)
    llm = LLMClient(
        ServerConfig(
            chat_api_base_url=chat_api_base_url,
            model=ModelConfig(priced_chat_model=priced_chat_model),
        ),
        use_host=True,
    )

    # Load experiment results
    if test_file:
        with open(test_file, "r") as f:
            exp_result = json.load(f)

        # Extract config parameters
        config = exp_result["config"]["exp_config"]
        domain = config["domain"]
        dialogue_openness = config["dialogue_openness"]
        pickiness = config["pickiness"]
        preference_uncertainty = config["preference_uncertainty"]
        time_pressure = config["time_pressure"]
    else:
        raise ValueError(
            "test_file argument is required to load experiment results and config parameters."
        )

    # Extract dialogues from the single test file
    dialogues = extract_dialogue_history(exp_result["results"], include_internal=True)

    # Synthesize user profiles with config parameters
    profiles_user, _ = synthesize_user_profile(
        domain=domain,
        dialogue_openness=dialogue_openness,
        pickiness=pickiness,
        preference_uncertainty=preference_uncertainty,
        time_pressure=time_pressure,
    )

    # Process dialogues in parallel with 20 workers
    score_summary = {
        "hallucinate_ratios": [],
        "resps": [],
    }

    # Use ThreadPoolExecutor to process multiple dialogues concurrently
    with ThreadPoolExecutor(max_workers=10) as executor:
        # Submit all tasks
        future_to_idx = {
            executor.submit(process_single_dialogue, user_profile, dialogue, llm): idx
            for idx, (user_profile, dialogue) in enumerate(
                zip(profiles_user, dialogues)
            )
        }

        # Collect results with progress bar
        results = [None] * len(dialogues)
        with tqdm(
            total=len(dialogues),
            desc=f"Processing {test_file}",
        ) as pbar:
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    hallucinate_ratio, analysis_dict = future.result()
                    results[idx] = (hallucinate_ratio, analysis_dict)
                except Exception as e:
                    print(f"Error processing dialogue {idx}: {e}")
                    results[idx] = (0.0, None)
                pbar.update(1)
    # Collect results in order
    for hallucinate_ratio, analysis_dict in results:
        score_summary["hallucinate_ratios"].append(hallucinate_ratio)
        score_summary["resps"].append(analysis_dict)

    return score_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate believability metrics across experiment results"
    )
    parser.add_argument(
        "--test_file",
        type=str,
        default=None,
        help="Path to test file (optional)",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="results/believability_summary.json",
        help="Path to save the output JSON file",
    )
    parser.add_argument(
        "--priced_chat_model",
        type=str,
        default=PRICED_CHAT_MODEL,
        help="Priced chat model name for the evaluator LLM",
    )
    parser.add_argument(
        "--chat_api_base_url",
        type=str,
        default="<your-server>:8001",
        help="Base URL for the chat API server",
    )
    args = parser.parse_args()

    score_summary = get_believability_results(
        chat_api_base_url=args.chat_api_base_url,
        test_file=args.test_file,
    )
    save_summary_to_json(score_summary, save_path=args.output_path)
