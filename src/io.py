import json
import os


def save_to_json(results, save_to):
    # check dir existence
    dir_name = os.path.dirname(save_to)
    os.makedirs(dir_name, exist_ok=True)
    with open(save_to, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Results saved to {save_to}")
