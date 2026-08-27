"""Data Schema for User Profiles:

user_profile_schema = [
    {
        "Preference": "Describe the user's general preference here.", # Extract with the prompt specified in CSales.
        "Personality": {
            "Dialogue Openness": "",  # Active, Passive, Neutral
            "Decision-making Style": "",  # Rational, Dependent, Intuitive
            "Pickiness": 1,  # Integer, from 1 to 5
        },
        "Expected Price Range": [
            20,
            1500,
        ],  # Decide by the price distribution of the most recently bought categories.
        "Current Needs": "Describe the user's current needs here.", # Let LLM describe items in the most recently bought categories.
        "Purchase History": [],  # List of item dicts, excluding the most recently bought item.
    },
]

"""

from src.user_profile.get_user_profile import get_profile_by_user_id, get_user_ids
from src.util import filter_item_information

# PICKINESS_DESCRIPTIONS = {
#     1: "Hardly ever picky. Goes with the flow, open to most options, and rarely complains. Happy to adapt to others’ choices.",
#     2: "Has a few preferences but is still flexible. Might voice opinions occasionally, yet usually compromises easily.",
#     3: "Balances between open-mindedness and discernment. Likes things “a certain way” but can adjust if needed. Has clear likes/dislikes but isn’t rigid.",
#     4: "Has strong opinions and high standards. Prefers familiar or well-curated options and can be dissatisfied when things don’t meet expectations.",
#     5: "Very particular and detail-oriented. Insists on things being done exactly to personal preference; hard to please, but often has refined or meticulous taste.",
# }

PICKINESS_DESCRIPTIONS = {
    1: "Hardly ever picky. Goes with the flow, open to most options, and rarely complains. Happy to adapt to others’ choices.",
    2: "Balances between open-mindedness and discernment. Likes things “a certain way” but can adjust if needed. Has clear likes/dislikes but isn’t rigid.",
    3: "Very particular and detail-oriented. Insists on things being done exactly to personal preference; hard to please, but often has refined or meticulous taste.",
}
# DECISION_MAKING_STYLE_DESCRIPTIONS = {
#     "Intuitive": "Making a choice based on emotions or past experiences rather than a thorough analysis of all available details.",
#     "Dependent": "Making a choice influenced by others’ opinions rather than conducting a thorough personal analysis.",
#     "Rational": "Making a choice by focusing on product details, comparing options, and logically analyzing the decision before purchasing.",
# }
DIALOGUE_OPENNESS_DESCRIPTIONS = {
    "Active": "Willing to share detailed reasons and explanations.",
    "Neutral": "Neither actively sharing nor avoiding explanations.",
    "Passive": "Unwilling to share detailed reasons or explanations.",
}

EXPERTISE_DESCRIPTIONS = {
    1: "Limited knowledge about the product category. Relies on basic information and general impressions when making decisions.",
    2: "Moderate understanding of the product category. Can evaluate common features and make informed comparisons between options.",
    3: "Extensive knowledge about the product category. Able to assess advanced features, technical specifications, and make expert-level evaluations.",
}

TIME_PRESSURE_DESCRIPTIONS = {
    1: "Low time pressure. The user has ample time to research, compare options, and make a well-considered decision without feeling rushed.",
    2: "Moderate time pressure. The user has some time constraints but can still allocate a reasonable amount of time to evaluate options before making a decision.",
    3: "High time pressure. The user needs to make a quick decision with limited time for research or comparison, often leading to more impulsive choices.",
}


def format_likert_scale_description(attr_name: str, value: int | str) -> str:
    if attr_name == "Time Pressure":
        desc = TIME_PRESSURE_DESCRIPTIONS.get(value, "")
    elif attr_name == "Pickiness":
        desc = PICKINESS_DESCRIPTIONS.get(value, "")
    elif attr_name == "Product-Specific Expertise":
        # Preference uncertainty is used to represent expertise inversely.
        value = 4 - value
        desc = EXPERTISE_DESCRIPTIONS.get(value, "")
    elif attr_name == "Dialogue Openness":
        desc = DIALOGUE_OPENNESS_DESCRIPTIONS.get(value, "")
    else:
        desc = ""

    return f"{value}: {desc}"


def concat_ideal_points(
    current_needs: dict[str, str | int | dict],
) -> str:
    """Concatenate ideal points into a single string description."""

    def normalize(weight: float) -> float:
        return round(weight / sum(weights), 2) if sum(weights) > 0 else 0

    ideal_points = current_needs.get("precise_attributes", {})
    descriptions = []
    weights = [details.get("weight", 0) for details in ideal_points.values()]
    for attr, details in ideal_points.items():
        value = details.get("description", "")
        importance = normalize(details.get("weight", 0))
        descriptions.append(f"{attr} should be {value} (Importance: {importance})")
    return f"I wanna buy {current_needs['product_name']}. " + "; ".join(descriptions)


# def load_user_profile() -> tuple[list[dict[str, any]], list[dict[str, any]]]:
#     # 1. Add Category Path to the object following the above schema.
#     # 2. (Optional) Summarize or format Purchase History.
#     user_ids = get_user_ids()["user_ids"]
#     user_profiles = [get_profile_by_user_id(user_id) for user_id in user_ids]

#     for_user_agent = [
#         {
#             **{k: v for k, v in profile.items() if k != "Last Bought Item"},
#             "Personality": {
#                 k: format_likert_scale_description(k, v)
#                 for k, v in profile["Personality"].items()
#             },
#             "Purchase History": filter_item_information(profile["Purchase History"]),
#             "Category Path": profile["Last Bought Item"][0].get("categories", []),
#         }
#         for profile in user_profiles
#     ]
#     for_sales_agent = [
#         {
#             "Preference": profile["Preference"],
#             "Personality": {
#                 k: format_likert_scale_description(k, v)
#                 for k, v in profile["Personality"].items()
#             },
#             "Purchase History": filter_item_information(profile["Purchase History"]),
#         }
#         for profile in user_profiles
#     ]

#     # Log keys used for user agent and for sales agent
#     # print(
#     #     f"User Agent Profile Keys: {list(for_user_agent[0].keys())}, {list(for_user_agent[0]['Scenario'].keys())}, {list(for_user_agent[0]['Personality'].keys())}"
#     # )
#     # print(
#     #     f"Sales Agent Profile Keys: {list(for_sales_agent[0].keys())}, {list(for_sales_agent[0]['Personality'].keys())}"
#     # )
#     return for_user_agent, for_sales_agent


def synthesize_user_profile(
    domain: str,
    dialogue_openness: str,
    pickiness: int,
    preference_uncertainty: int,
    time_pressure: int,
) -> tuple[list[dict[str, any]], list[dict[str, any]]]:
    """Synthesize a user profile description for prompting LLMs."""
    user_ids = get_user_ids(domain)["user_ids"]
    user_profiles = [get_profile_by_user_id(user_id, domain) for user_id in user_ids]
    print(f"Synthesizing {len(user_profiles)} user profiles.")

    synthesized_personality = {
        "Dialogue Openness": dialogue_openness,
        "Pickiness": pickiness,
        "Preference Uncertainty": preference_uncertainty,
    }
    for_user_agent = [
        {
            "Personality": {
                k: format_likert_scale_description(k, v)
                for k, v in synthesized_personality.items()
            },
            "Scenario": {
                "Time Pressure": format_likert_scale_description(
                    "Time Pressure", time_pressure
                ),
                "Product-Specific Expertise": format_likert_scale_description(
                    "Product-Specific Expertise", preference_uncertainty
                ),
                "Preference Uncertainty": preference_uncertainty,
                "Budget": profile.get("Expected Price Range", [0, 0]),
                "Current Needs": profile["Current Needs"]["vague_descriptions"]
                if preference_uncertainty >= 2
                else concat_ideal_points(profile["Current Needs"]),
                **(
                    {
                        "Precise Attributes": profile["Current Needs"].get(
                            "precise_attributes", {}
                        )
                    }
                    if preference_uncertainty < 2
                    else {}
                ),
            },
            # "Purchase History": filter_item_information(profile["Purchase History"]),
            "Category Path": profile["Last Bought Item"][0].get("categories", []),
        }
        for profile in user_profiles
    ]
    for_sales_agent = [
        {
            "Preference": profile["Preference"],
            "Personality": {
                k: format_likert_scale_description(k, v)
                for k, v in synthesized_personality.items()
                if k != "Preference Uncertainty"
            },
            # "Purchase History": filter_item_information(profile["Purchase History"]),
        }
        for profile in user_profiles
    ]

    # Log keys used for user agent and for sales agent
    print(
        f"User Agent Profile Keys: {list(for_user_agent[0].keys())}, {list(for_user_agent[0]['Scenario'].keys())}, {list(for_user_agent[0]['Personality'].keys())}"
    )
    print(
        f"Sales Agent Profile Keys: {list(for_sales_agent[0].keys())}, {list(for_sales_agent[0]['Personality'].keys())}"
    )
    return for_user_agent, for_sales_agent


if __name__ == "__main__":
    # Illustration of needed helper functions:
    # from src.tool.category_tree import AmazonCategoryTree, CategoryTree

    # tree = AmazonCategoryTree("Electronics")

    # # Get Items by 'parent_asin':
    # parent_asin = "B004E2Z88O"
    # item_ids = tree.parent_asin_to_item_ids.get(parent_asin, [])
    # items = tree.get_item_by_ids(item_ids)

    # # Get Items by 'categories':
    # categories = ["Electronics", "Television & Video", "Televisions"]
    # item_ids = tree.get_item_ids_by_category_path(categories)
    # items = tree.get_item_by_ids(item_ids)
    # profiles_for_user, profiles_for_sales = load_user_profile()
    profiles_for_user, profiles_for_sales = synthesize_user_profile(
        domain="Electronics",
        dialogue_openness="Neutral",
        pickiness=3,
        preference_uncertainty=1,
        time_pressure=1,
    )
    print(profiles_for_user[0])
    print(profiles_for_sales[0])
