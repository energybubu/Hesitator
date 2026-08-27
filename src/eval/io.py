import json
import os

import numpy as np


def get_exp_config():
    result_dir = "results"
    domain = "Electronics"
    num_users = 20
    max_turns = 20
    dialogue_openness_list = ["Active", "Neutral", "Passive"]
    pickiness_list = [1, 2, 3, 4, 5]
    return {
        "result_dir": result_dir,
        "domain": domain,
        "num_users": num_users,
        "max_turns": max_turns,
        "dialogue_openness_list": dialogue_openness_list,
        "pickiness_list": pickiness_list,
    }


def get_exp_names() -> list[str]:
    config = get_exp_config()
    return [
        f"{dialogue_openness}_{pickiness}"
        for dialogue_openness in config["dialogue_openness_list"]
        for pickiness in config["pickiness_list"]
    ]


def get_exp_file_paths() -> dict[str, str]:
    config = get_exp_config()

    exp_names = get_exp_names()
    return {
        exp_name: f"{config['result_dir']}/{exp_name}/{config['domain']}_{config['max_turns']}_{config['num_users']}.json"
        for exp_name in exp_names
    }


def get_exp_results() -> dict[str, list[dict[str, any]]]:
    exp_results = {}
    for exp_name, file_name in get_exp_file_paths().items():
        # check file existence
        try:
            with open(file_name, "r") as f:
                exp_results[exp_name] = json.load(f)
        except FileNotFoundError:
            print(f"File not found: {file_name}")
            continue

    return exp_results


def aggregate_final_believability(believability_data, save_path: str):
    exp_names = get_exp_names()
    summary = {}
    for exp_name in exp_names:
        if exp_name not in believability_data:
            continue
        summary[exp_name] = {}
        if exp_name not in believability_data:
            believability_data[exp_name] = {
                "believability_mean": None,
                "believability_std": None,
            }
        hallucinate_ratios = believability_data[exp_name]["hallucinate_ratios"]
        role_accuracies = believability_data[exp_name]["role_accs"]
        summary[exp_name]["hallucinate_mean"] = round(
            np.mean(hallucinate_ratios) if hallucinate_ratios else 0.0, 4
        )

        summary[exp_name]["role_accs_mean"] = round(
            np.mean(role_accuracies) if role_accuracies else 1.0, 4
        )

    save_summary_to_json(summary, save_path=save_path)


def save_summary_to_json(summary: dict, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(summary, f, indent=2)
