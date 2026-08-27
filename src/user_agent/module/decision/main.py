"""Independent Decision Module for item selection and hesitation assessment.

This module can be imported and used by any user agent that needs
decision-making (item selection + hesitation) capabilities.
"""

import json
import math
import random

from langchain_core.output_parsers import PydanticOutputParser

from src.tool.api_calls import LLMClient
from src.user_agent.module.decision.prompt import (
    BASIC_RATING_SYS,
    BASIC_RATING_USER,
    HESITATION_SYS,
    HESITATION_USER,
    PERSONA_BLOCK,
    SELECT_ITEM_SYS,
    SELECT_ITEM_USER,
)
from src.user_agent.module.decision.schema import (
    BasicRatingSchema,
    HesitationSchema,
    SelectedItemSchema,
)


class DecisionModule:
    """Select items and hesitate."""

    def __init__(self, llm_client: LLMClient, ablation_mode: str = "none"):
        self.llm_client = llm_client
        self.ablation_mode = ablation_mode

    def _generate_hesitation_rationale(
        self, hesitation_score: dict, profile: dict
    ) -> str:
        """Generate template-based rationale in first-person perspective."""
        templates = {
            "assortment_size": (
                "I'm overwhelmed by too many options",
                "narrow down choices or recommend fewer top options",
            ),
            "number_of_attributes": (
                "I'm struggling with too many product dimensions to consider",
                "focus on the most important attributes for my needs",
            ),
            "presentation_format_complexity": (
                "I find the way options are organized confusing",
                "present information in a clearer, simpler format",
            ),
            "presence_of_dominant_option": (
                "I can't identify a clearly best option",
                "help me see which option stands out or guide me to the best fit",
            ),
            "attribute_alignability": (
                "I find it hard to compare products with multiple non-aligned attributes",
                "standardize comparisons with aligned attributes",
            ),
            "preference_uncertainty": (
                "I'm unsure about my own preferences",
                "ask clarifying questions to help me identify priorities",
            ),
            "time_pressure": (
                "I feel rushed to decide",
                "provide quick summaries",
            ),
        }

        dimension_scores = [
            (
                "assortment_size",
                hesitation_score["assortment_size"]["number_of_options"]["score"],
            ),
            ("time_pressure", int(profile["Scenario"]["Time Pressure"].split(":")[0])),
            (
                "preference_uncertainty",
                int(profile["Scenario"]["Preference Uncertainty"]),
            ),
        ]

        for sub_dim, value in hesitation_score["decision_task_difficulty"].items():
            dimension_scores.append((sub_dim, value["score"]))

        for sub_dim, value in hesitation_score["choice_set_complexity"].items():
            dimension_scores.append((sub_dim, value["score"]))

        high_dims = [(d, s) for d, s in dimension_scores if s == 3] or [
            (d, s) for d, s in dimension_scores if s >= 2
        ]

        if not high_dims:
            return "I'm experiencing general uncertainty and need more support."

        high_dims.sort(key=lambda x: (-x[1], x[0]))
        parts = ["I'm hesitating because:\n"]

        for i, (dim, score) in enumerate(high_dims, 1):
            if dim in templates:
                desc, assist = templates[dim]
                parts.append(f"{i}. {desc} (score: {score}/3). Please {assist}.")

        return "\n".join(parts)

    def basic_rating(self, profile, sales_msg: str) -> dict:
        """Get basic objective rating score via LLM (ablation: replaces item selector)."""
        parser = PydanticOutputParser(pydantic_object=BasicRatingSchema)

        messages = [
            {
                "role": "system",
                "content": BASIC_RATING_SYS.format(
                    persona_block=PERSONA_BLOCK.format(
                        profile=json.dumps(profile, indent=2)
                    ),
                    format_instructions=parser.get_format_instructions(),
                ),
            },
            {
                "role": "user",
                "content": BASIC_RATING_USER.format(
                    dialogue_history=sales_msg,
                ),
            },
        ]
        print("========Basic Rating (Ablation: no item selector)========")
        print(sales_msg)
        return self.llm_client.structured_generate(
            messages, parser, schema=BasicRatingSchema
        )

    def _basic_rating_accept(
        self, profile, sales_msg: str
    ) -> dict[str, bool | str | dict]:
        """Ablation: Replace item selector with basic objective rating.

        Accept thresholds based on pickiness:
          pickiness=1 → accept if objective_score >= 3
          pickiness=2 → accept if objective_score >= 4
          pickiness=3 → accept if objective_score >= 5
        """
        rating = self.basic_rating(profile, sales_msg)
        print(json.dumps(rating, indent=2))

        result = dict(rating)
        contains_rec = rating.get("contains_recommendation", False)
        objective_score = rating.get("objective_score", {}).get("score", 0)

        if not contains_rec:
            result["make_purchase"] = False
            result["attribute_mismatch_rationale"] = ""
            return result

        # Determine acceptance threshold from pickiness
        pickiness_str = profile.get("Personality", {}).get("Pickiness", "2:")
        pickiness = int(pickiness_str.split(":")[0])
        thresholds = {1: 3, 2: 4, 3: 5}
        threshold = thresholds.get(pickiness, 4)

        make_purchase = objective_score >= threshold
        result["make_purchase"] = make_purchase
        result["pickiness"] = pickiness
        result["acceptance_threshold"] = threshold

        if not make_purchase:
            result["attribute_mismatch_rationale"] = (
                f"Objective score {objective_score} is below acceptance threshold "
                f"{threshold} (pickiness={pickiness})."
            )
        else:
            result["attribute_mismatch_rationale"] = ""

        return result

    @staticmethod
    def _interpolate(value: int, low: float, high: float) -> float:
        return low + (value - 1) * (high - low) / 2

    @staticmethod
    def _get_pred_d(A: float, S: float, T: float, P: float) -> float:
        intercept, coef_S, coef_T, coef_P = 0.41, 0.55, 0.37, 0.32
        A_high, A_low = 1.22 / intercept, -0.18 / intercept
        S_high, S_low = 0.48 / coef_S, -1.65 / coef_S
        T_high, T_low = 0.81 / coef_T, -0.59 / coef_T
        P_high, P_low = 1.21 / coef_P, -1.34 / coef_P

        A_i = DecisionModule._interpolate(A, A_low, A_high)
        S_i = DecisionModule._interpolate(S, S_low, S_high)
        T_i = DecisionModule._interpolate(T, T_low, T_high)
        P_i = DecisionModule._interpolate(P, P_low, P_high)

        d = intercept * A_i + coef_S * S_i + coef_T * T_i + coef_P * P_i
        print(f"Calculated d value: {d}")
        return d

    @staticmethod
    def _calculate_p_adjust(d: float) -> float:
        """Calculate final accept probability based on d value."""
        d = max(-math.pi / 2, min(d, math.pi / 2))
        try:
            inner = math.asin(math.sqrt(0.5)) - d / 2.0
            return math.sin(inner) ** 2
        except ValueError:
            return 0.5

    def _cal_accept_prob(self, hesitation: dict, profile: dict) -> float:
        """Calculate the current accept probability based on hesitation analysis."""
        A = hesitation["assortment_size"]["number_of_options"]["score"]

        choice_set = hesitation["choice_set_complexity"]
        S = sum(v["score"] for v in choice_set.values()) / len(choice_set)

        time_pressure = int(profile["Scenario"]["Time Pressure"].split(":")[0])
        decision_task = hesitation["decision_task_difficulty"]
        T = (sum(v["score"] for v in decision_task.values()) + time_pressure) / (
            len(decision_task) + 1
        )

        P = int(profile["Scenario"]["Preference Uncertainty"])
        print(f"A: {A}, S: {S}, T: {T}, P: {P}")

        d = self._get_pred_d(A, S, T, P)
        return self._calculate_p_adjust(d)

    def _run_hesitation_pipeline(
        self,
        final_decision: dict,
        profile: dict,
        sales_msg: str,
    ):
        """Run the hesitation module pipeline after item selection accepts."""
        hesitation_score = self.hesitate(profile, sales_msg)
        print(json.dumps(hesitation_score, indent=2))
        current_accept_prob = self._cal_accept_prob(hesitation_score, profile)

        rand_val = random.random()
        print(f"Accept Probability: {current_accept_prob}, Random Value: {rand_val}")
        hesitation_score["random_value"] = rand_val
        final_decision["hesitation_analysis"] = hesitation_score
        if rand_val < current_accept_prob:
            final_decision["decision"] = "purchase"
        else:
            final_decision["decision"] = "hesitate"
            final_decision["rationale"] = self._generate_hesitation_rationale(
                hesitation_score, profile
            )

    def _make_decision_no_item_selector(self, profile, sales_msg: str) -> dict:
        """Ablation: replace item selector with basic rating, keep hesitation."""
        final_decision: dict[str, str | dict] = {}
        decision = self._basic_rating_accept(profile, sales_msg)
        final_decision["item_selector"] = decision
        final_decision["ablation_mode"] = "no_item_selector"
        print(json.dumps(decision, indent=2))

        if decision["make_purchase"]:
            self._run_hesitation_pipeline(final_decision, profile, sales_msg)
        else:
            final_decision["decision"] = "reject"
            final_decision["rationale"] = decision.get(
                "attribute_mismatch_rationale", ""
            )
        return final_decision

    def _make_decision_no_hesitation(self, profile, sales_msg: str) -> dict:
        """Ablation: use item selector, skip hesitation module entirely."""
        final_decision: dict[str, str | dict] = {}
        decision = self.select_items(profile, sales_msg)
        final_decision["item_selector"] = decision
        final_decision["ablation_mode"] = "no_hesitation"
        print(json.dumps(decision, indent=2))

        if decision["make_purchase"]:
            final_decision["decision"] = "purchase"
        else:
            final_decision["decision"] = "reject"
            final_decision["rationale"] = decision.get(
                "attribute_mismatch_rationale", ""
            )
        return final_decision

    def _make_decision_full(self, profile, sales_msg: str) -> dict:
        """Default: full model with both item selector and hesitation."""
        final_decision: dict[str, str | dict] = {}
        decision = self.select_items(profile, sales_msg)
        final_decision["item_selector"] = decision
        print(json.dumps(decision, indent=2))

        if decision["make_purchase"]:
            self._run_hesitation_pipeline(final_decision, profile, sales_msg)
        else:
            final_decision["decision"] = "reject"
            final_decision["rationale"] = decision.get(
                "attribute_mismatch_rationale", ""
            )
        return final_decision

    def make_decision(self, profile, sales_msg: str) -> dict[str, str]:
        """Make a final decision: purchase, hesitate, or reject."""
        if self.ablation_mode == "no_item_selector":
            return self._make_decision_no_item_selector(profile, sales_msg)
        if self.ablation_mode == "no_hesitation":
            return self._make_decision_no_hesitation(profile, sales_msg)
        return self._make_decision_full(profile, sales_msg)

    def _calculate_wadd_score(
        self, item_scores: dict[str, float], profile: dict
    ) -> float:
        """Calculate WADD score for an item using profile attribute weights."""
        precise_attrs = profile.get("Scenario", {}).get("Precise Attributes", {})
        if not precise_attrs:
            # Fallback: equal weights if no precise attributes
            return sum(item_scores.values()) / len(item_scores) if item_scores else 0.0

        total_weight = sum(attr.get("weight", 0) for attr in precise_attrs.values())
        if total_weight == 0:
            return 0.0

        wadd_score = 0.0
        for attr_name, attr_info in precise_attrs.items():
            weight = attr_info.get("weight", 0) / total_weight  # Normalize
            score = item_scores.get(attr_name, 0.0)
            wadd_score += weight * score

        return wadd_score

    def _get_pickiness_threshold(self, profile: dict) -> float:
        """Get acceptance threshold based on pickiness level."""
        # Extract pickiness from profile (format: "X: description")
        pickiness_str = profile.get("Personality", {}).get("Pickiness", "2:")
        pickiness = int(pickiness_str.split(":")[0])
        # Higher pickiness = higher threshold (harder to satisfy)
        thresholds = {1: 0.7, 2: 0.8, 3: 0.9}
        return thresholds.get(pickiness, 0.8)

    def select_items(self, profile, sales_msg: str) -> dict[str, bool | str]:
        parser = PydanticOutputParser(pydantic_object=SelectedItemSchema)

        messages = [
            {
                "role": "system",
                "content": SELECT_ITEM_SYS.format(
                    persona_block=PERSONA_BLOCK.format(
                        profile=json.dumps(profile, indent=2)
                    ),
                    format_instructions=parser.get_format_instructions(),
                ),
            },
            {
                "role": "user",
                "content": SELECT_ITEM_USER.format(
                    dialogue_history=sales_msg,
                ),
            },
        ]
        print("========Item Selection history========")
        print(sales_msg)
        llm_result = self.llm_client.structured_generate(
            messages, parser, schema=SelectedItemSchema
        )

        # Rule-based WADD calculation and threshold check
        result = dict(llm_result)
        item_scores = result.get("item_attribute_scores", {})

        if not result.get("contain_recommendations") or not item_scores:
            result["make_purchase"] = False
            result["selected_item"] = None
            result["highest_wadd_score"] = 0.0
            result["attribute_mismatch_rationale"] = ""
            return result

        # Calculate WADD scores for all items
        wadd_scores = {
            item: self._calculate_wadd_score(scores, profile)
            for item, scores in item_scores.items()
        }

        # Find best item
        best_item = max(wadd_scores, key=wadd_scores.get) if wadd_scores else None
        best_score = wadd_scores.get(best_item, 0.0) if best_item else 0.0

        # Apply pickiness threshold
        threshold = self._get_pickiness_threshold(profile)
        make_purchase = best_score >= threshold

        result["selected_item"] = best_item
        result["highest_wadd_score"] = best_score
        result["make_purchase"] = make_purchase

        if not make_purchase:
            if not result.get("eba_surviving_items"):
                result["attribute_mismatch_rationale"] = (
                    f"No items passed filtering. {result.get('eba_elimination_reason', '')}"
                )
            else:
                result["attribute_mismatch_rationale"] = (
                    (
                        f"Best item '{best_item}' scored {best_score:.2f}, below threshold {threshold:.2f}."
                    )
                    + "\nThe most unaligned attributes are: "
                    + ", ".join(
                        sorted(
                            item_scores[best_item],
                            key=lambda k: item_scores[best_item][k],
                        )[:2],
                    )
                )
        else:
            result["attribute_mismatch_rationale"] = ""

        return result

    def hesitate(self, profile, sales_msg: str) -> dict[str, bool | str]:
        parser = PydanticOutputParser(pydantic_object=HesitationSchema)

        messages = [
            {
                "role": "system",
                "content": HESITATION_SYS.format(
                    persona_block=PERSONA_BLOCK.format(
                        profile=json.dumps(profile, indent=2)
                    ),
                    format_instructions=parser.get_format_instructions(),
                ),
            },
            {
                "role": "user",
                "content": HESITATION_USER.format(
                    dialogue_history=sales_msg,
                ),
            },
        ]

        print("========Hesitation history========")
        print(sales_msg)
        return self.llm_client.structured_generate(
            messages, parser, schema=HesitationSchema
        )
