import json
import os

from src.tool.category_tree import AmazonCategoryTree

# Cache for user profiles to avoid loading the same file multiple times
_user_profile_cache = {}
# Cache for category trees to avoid loading the same tree multiple times
_category_tree_cache = {}


def load_user_profile(domain: str = "Electronics"):
    """Load user profiles from JSON file with caching."""
    if domain in _user_profile_cache:
        return _user_profile_cache[domain]

    user_profile_path = f"src/user_profile/data/{domain}/user_profile_100.json"
    with open(user_profile_path, "r", encoding="utf-8") as f:
        users = json.load(f)

    _user_profile_cache[domain] = users
    return users


def load_category_tree(domain: str = "Electronics"):
    """Load category tree with caching."""
    if domain in _category_tree_cache:
        return _category_tree_cache[domain]

    tree = AmazonCategoryTree(domain)
    _category_tree_cache[domain] = tree
    return tree


def get_user_ids(domain: str = "Electronics"):
    """Return all user_ids"""
    users = load_user_profile(domain)
    user_ids = [u["user_id"] for u in users if "user_id" in u]
    return {"user_ids": user_ids}


def get_profile_by_user_id(user_id, domain: str = "Electronics"):
    tree = load_category_tree(domain)
    users = load_user_profile(domain)

    user_data = next((u for u in users if u["user_id"] == user_id), None)
    if not user_data:
        raise ValueError(f"User ID {user_id} not found in dataset.")

    purchase_history_asins = user_data.get("Purchase History", [])
    all_items = []
    for parent_asin in purchase_history_asins:
        item_ids = tree.parent_asin_to_item_ids.get(parent_asin, [])
        items = tree.get_item_by_ids(item_ids)
        all_items.extend(items)

    last_item_asins = user_data.get("Last Bought Item", [])
    last_item_ids = tree.parent_asin_to_item_ids.get(last_item_asins, [])
    last_item = tree.get_item_by_ids(last_item_ids)

    result = {
        "Preference": user_data.get("Preference", ""),
        "Personality": {
            "Dialogue Openness": user_data.get("Personality", {}).get(
                "Dialogue Openness", "Neutral"
            ),
            "Decision-making Style": user_data.get("Personality", {}).get(
                "Decision-making Style", "Rational"
            ),
            "Pickiness": user_data.get("Personality", {}).get("Pickiness", 3),
        },
        "Expected Price Range": user_data.get("Expected Price Range", [0, 0]),
        "Current Needs": user_data.get("Current Needs", ""),
        "Purchase History": all_items,
        "Last Bought Item": last_item,
    }
    return result


# Example usage:
if __name__ == "__main__":
    # ids = get_user_ids()
    # print(ids)
    profile = get_profile_by_user_id("AFTC6ZR5IKNRDG5JCPVNVMU3XV2Q")
    print(json.dumps(profile, indent=2))
