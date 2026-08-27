import argparse
import json
import re
import time
from typing import Any, Dict, List

import numpy as np
import openai
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from src.tool.category_tree import AmazonCategoryTree
from src.user_profile.prompt import (
    CURRENT_NEEDS_PROMPT,
    DECISION_PROMPT,
    OPENNESS_PROMPT,
    PREFERENCE_PROMPT,
)
from tqdm import tqdm

CATEGORY = "Electronics"

HF_REPO_ID = "<your-hf-repo>"
HF_FILENAME = f"{CATEGORY}_user_profile.json"
OUTPUT_FILE = "src/user_profile/data/Electronics_user_profile_Attribute_100.json"
MAX_TRIAL = 3

# vllm setting
BASE_URL = "http://localhost:8007/v1"
MODEL = "openai/gpt-oss-20b"
API_KEY = "EMPTY"


def load_user_profiles_from_hf(repo_id: str, filename: str) -> List[Dict[str, Any]]:
    # Download Electronics_user_profile.json from Huggingface dataset
    print(f"Downloading file from Hugging Face repo {repo_id}, file {filename} ...")
    local_path = hf_hub_download(
        repo_id=repo_id, filename=filename, repo_type="dataset"
    )

    with open(local_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Loaded {len(data)} user profiles")

    return data


def safe_json_parse(text: str) -> dict:
    try:
        return json.loads(text)
    except Exception as e1:
        pass
    # if purchase_history is too many, Decision-making Style may extract fail
    # need to parse output from ```json ```
    try:
        match = re.search(r"```json\s*(\{[\s\S]*?\})\s*```", text, re.MULTILINE)
        if match:
            inner_json = match.group(1).strip()
            print("Extract <```json> from LLM output")
            return json.loads(inner_json)
    except Exception as e2:
        pass

    print(f"Failed to parse JSON: {e1 if 'e1' in locals() else ''}")
    print(f"Raw output:\n{text}\n")  # Debug
    return {}


# ===================== PICKINESS =====================
def calculate_pickiness(reviews: List[Dict]) -> int:
    ratings = [
        float(r.get("review_rating", 0))
        for r in reviews
        if r.get("review_rating") is not None
    ]
    if not ratings:
        return 5
    avg_rating = sum(ratings) / len(ratings)
    # range cna be changed
    if 4.5 < avg_rating <= 5:
        return 1
    elif 4 < avg_rating <= 4.5:
        return 2
    elif 3 < avg_rating <= 4:
        return 3
    elif 2 < avg_rating <= 3:
        return 4
    else:
        return 5


# ===================== EXPECTED PRICE RANGE (BUDGET) =====================
def get_expected_price_range(
    categories: List[str], tree: AmazonCategoryTree
) -> List[float]:
    try:
        item_ids = tree.get_item_ids_by_category_path(categories)
        items = tree.get_item_by_ids(item_ids)
        prices = []
        for item in items:
            price_str = item.get("price", None)
            if not price_str:
                continue
            try:
                price = float(str(price_str).replace("$", "").replace(",", ""))
                if price > 0:
                    prices.append(price)
            except ValueError:
                continue
        if not prices:
            return [0, 0]
        # Pick 25th/75th percentile price in the category path of the latest bought item
        p25 = float(np.percentile(prices, 25))
        p75 = float(np.percentile(prices, 75))
        return [round(p25, 2), round(p75, 2)]
    except Exception as e:
        print(f"Error computing price range: {e}")
        return [0, 0]


def call_vllm(prompt: str, system_msg: str) -> dict:
    client = openai.OpenAI(base_url=BASE_URL, api_key=API_KEY)
    for trial in range(1, MAX_TRIAL + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
            )
            text = response.choices[0].message.content.strip()
            # print(f"text = {text}\n")
            result = safe_json_parse(text)
            if result:
                return result
        except Exception as e:
            print(f"[Trial {trial}] Error: {e}")
        if trial < MAX_TRIAL:
            print(f"Retrying ({trial}/{MAX_TRIAL})...\n")
            time.sleep(1)
    return {}


def analyze_preference_vllm(reviews: List[Dict[str, Any]]) -> str:
    reviews_text = ""
    for idx, item_data in enumerate(reviews, 1):
        reviews_text += f"\n[{idx}] Item Title: {item_data.get('item_title', '')}\n"
        reviews_text += f"Item Description: {item_data.get('item_description', '')}\n"
        reviews_text += f"Rating: {item_data.get('review_rating', '')}\n"
        reviews_text += f"Review Text: {item_data.get('review_text', '')}\n"
    prompt = PREFERENCE_PROMPT.format(reviews_text=reviews_text)
    system_msg = (
        "You are an expert at analyzing customer preferences. Respond with JSON only."
    )
    result = call_vllm(prompt, system_msg)
    return result.get("Preference", "Unknown")


def analyze_openness_vllm(reviews: List[Dict[str, Any]]) -> str:
    reviews_text = ""
    for idx, item_data in enumerate(reviews, 1):
        reviews_text += f"\n[{idx}] Review Text: {item_data.get('review_text', '')}\n"
    prompt = OPENNESS_PROMPT.format(reviews_text=reviews_text)
    system_msg = (
        "You are an expert at analyzing communication style. Respond with JSON only."
    )
    result = call_vllm(prompt, system_msg)
    return result.get("Dialogue Openness", "Unknown")


def analyze_decision_vllm(reviews: List[Dict[str, Any]]) -> str:
    reviews_text = ""
    for idx, item_data in enumerate(reviews, 1):
        reviews_text += f"\nItem {idx} ID: {item_data.get('item_id', '')}\n"
        reviews_text += f"Item Title: {item_data.get('item_title', '')}\n"
        reviews_text += f"Review Text: {item_data.get('review_text', '')}\n"
    prompt = DECISION_PROMPT.format(reviews_text=reviews_text)
    # print(prompt)
    system_msg = "You are an expert at analyzing customer decision-making patterns. Respond with JSON only."
    result = call_vllm(prompt, system_msg)
    # print(f"result = {result}\n")

    return result.get("overall_decision_making_style", "Unknown")


def analyze_current_needs_vllm(last_item: Dict[str, Any]) -> str:
    item_info = (
        f"Item Title: {last_item.get('item_title', '')}\n"
        f"Item Categories: {', '.join(last_item.get('item_categories', []))}\n"
        f"Item Description: {' '.join(last_item.get('item_description', []))}\n"
        f"Review Text: {last_item.get('review_text', '')}"
    )
    prompt = CURRENT_NEEDS_PROMPT.format(item_info=item_info)
    system_msg = "You are a helpful e-commerce assistant. Respond with JSON only."
    result = call_vllm(prompt, system_msg)
    return result.get("current_needs", "Unknown")


def generate_json(repo_id: str, filename: str, output_file: str, max_users: int = None):
    print(f"Loading user profiles from HF repo {repo_id}/{filename} ...")
    user_profiles = load_user_profiles_from_hf(repo_id, filename)
    # max_users: process user number
    if max_users:
        user_profiles = user_profiles[:max_users]
        print(f"Limiting to first {max_users} users")

    # retrieve item data by tree
    tree = AmazonCategoryTree(CATEGORY)
    combined_list: List[Dict[str, Any]] = []
    successful = 0
    failed = 0
    total_time = 0

    with tqdm(total=len(user_profiles), desc="Processing users", unit="user") as pbar:
        for user_data in user_profiles:
            user_id = user_data.get("user_id", "unknown_user")
            start_time = time.time()
            try:
                reviews = user_data.get("all_reviews", [])
                if not reviews:
                    raise ValueError("No reviews found")
                last_item = reviews[-1]

                preference = analyze_preference_vllm(reviews)
                openness = analyze_openness_vllm(reviews)
                decision = analyze_decision_vllm(reviews)
                pickiness = calculate_pickiness(reviews)
                expected_price = get_expected_price_range(
                    last_item.get("item_categories", []), tree
                )
                current_needs = analyze_current_needs_vllm(last_item)

                purchase_history = [r.get("item_id", "") for r in reviews[:-1]]
                last_item_id = reviews[-1].get("item_id", "") if reviews else ""

                combined_list.append(
                    {
                        "user_id": user_id,
                        "user_idx": user_data.get("user_idx", -1),
                        "review_cnt": user_data.get("review_cnt", 0),
                        "Preference": preference,
                        "Personality": {
                            "Dialogue Openness": openness,
                            "Decision-making Style": decision,
                            "Pickiness": pickiness,
                        },
                        "Expected Price Range": expected_price,
                        "Current Needs": current_needs,
                        "Purchase History": purchase_history,
                        "Last Bought Item": last_item_id,
                    }
                )

                successful += 1
                elapsed = time.time() - start_time
                total_time += elapsed
                pbar.set_postfix(
                    {
                        "User": user_id,
                        "Time": f"{elapsed:.1f}s",
                        "Avg": f"{total_time / successful:.1f}s",
                    }
                )
                pbar.update(1)

            except Exception as e:
                failed += 1
                print(f"Error processing {user_id}: {e}")
                pbar.update(1)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(combined_list, f, indent=2, ensure_ascii=False)

    print(f"Successful: {successful}, Failed: {failed}")


# ===================== MAIN =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Generate user profile by {MODEL}...")
    parser.add_argument(
        "--max_users", type=int, default=None, help="Limit number of users to process"
    )
    args = parser.parse_args()

    print(f"Model: {MODEL}")
    print(f"Base URL: {BASE_URL}")
    print(f"HF Repo: {HF_REPO_ID}, File: {HF_FILENAME}")
    print(f"Output: {OUTPUT_FILE}")
    if args.max_users:
        print(f"Max Users: {args.max_users}")

    generate_json(HF_REPO_ID, HF_FILENAME, OUTPUT_FILE, args.max_users)
