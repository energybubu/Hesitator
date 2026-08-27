import json
import re

from src.tool.api_calls import LLMClient
from src.user_agent.base_user_agent import UserAgent
from src.user_agent.module.decision import DecisionModule
from src.user_agent.recusersim.prompt import (
    ACTION_SELECTION_SYS,
    ACTION_SELECTION_USER,
    RATING_PROMPT_SYS,
    RATING_PROMPT_USER,
    RESPONSE_GENERATION_SYS,
    RESPONSE_GENERATION_USER,
    RESPONSE_REFINEMENT_SYS,
    RESPONSE_REFINEMENT_USER,
)
from src.util import format_dialogue_history
from src.var import ServerConfig


class RecUserSim(UserAgent):
    """Reproduce RecUserSim introduced by Huawei."""

    def __init__(self, config: ServerConfig):
        self.dialogue_history = []
        self.profile = {}
        self.purchased = False
        self.end_conversation = False
        self.llm_client = LLMClient(config, use_host=config.user_agent_use_host)
        # Optional decision module for hesitation-aware decision making
        self.use_decision_module = config.use_decision_module
        if self.use_decision_module:
            self.decision_module = DecisionModule(
                llm_client=self.llm_client, ablation_mode=config.ablation_mode
            )

    def fit(self, profile):
        """Reset the user agent's state for a new conversation."""
        self.profile = profile

    def get_initial_message(self):
        """Return the initial message from the user to start the conversation."""
        messages = [
            {
                "role": "user",
                "content": f"Based on the profile, generate an initial message to start a conversation with the sales agent. You can greet the agent and express your current needs. Align your speaking style with your personality.\n[User Profile]\n{self.profile}",
            }
        ]
        content = self.llm_client.generate(messages)
        self.dialogue_history.append({"role": "user", "content": content})
        return content

    def process_turn(self, sales_msg):
        """
        Process the sales agent's message and return the user's response.
        Update internal state.
        """
        self.dialogue_history.append({"role": "assistant", "content": sales_msg})
        self.dialogue_history.append({"role": "user"})

        # Step 1: Rate / evaluate the sales agent's response
        internal_state = None
        if self.use_decision_module:
            internal_state = self.decision_module.make_decision(self.profile, sales_msg)
            print("========Decision Module========")
            print(internal_state)
        else:
            internal_state = self.rate_sales_agent(sales_msg)
            print("========User Ratings========")
            print(internal_state)
        self.dialogue_history[-1]["internal_state"] = internal_state

        # Step 2: Select actions based on profile, history, and ratings
        actions = self.select_actions(internal_state)
        self.dialogue_history[-1]["actions"] = actions
        print("========User Selected Actions========")
        print(actions)

        # Step 3: Generate response
        response = self.generate_response(internal_state, actions)
        self.dialogue_history[-1]["draft"] = response
        print("======User Draft=======")
        print(response)

        # Step 4: Refine response and confirm decision
        refined_response = self.refine_response(response, actions)
        self.dialogue_history[-1]["content"] = refined_response
        print("======Refined User Response=======")
        print(refined_response)

        # Check if user decided to end conversation or make a purchase
        if "end_conversation" in actions:
            self.end_conversation = True
            if self.use_decision_module:
                # Use decision module verdict to confirm purchase
                if internal_state and internal_state.get("decision") == "purchase":
                    self.purchased = True
            else:
                # Original rating-based logic
                if (
                    internal_state.get("recommendation_quality", {}).get(
                        "final_score", 0
                    )
                    >= 3.5
                ):
                    self.purchased = True

        return refined_response

    def rate_sales_agent(self, sales_msg):
        """Generate ratings for the sales agent's response."""
        messages = [
            {
                "role": "system",
                "content": RATING_PROMPT_SYS,
            },
            {
                "role": "user",
                "content": RATING_PROMPT_USER.format(
                    profile=self.profile,
                    dialogue_history=format_dialogue_history(self.dialogue_history),
                    sales_msg=sales_msg,
                ),
            },
        ]
        response_text = self.llm_client.generate(messages)
        return self._parse_ratings(response_text)

    def _parse_ratings(self, rating_text):
        """
        Parse the ratings from the LLM's response.

        Returns a structured dictionary containing:
        - language_quality: naturalness, fluency, clarity scores with justifications
        - action_quality: score and justification for action selection and intent understanding
        - recommendation_quality: objective score, subjective modifiers, and final score with justifications
        """
        ratings = {}
        try:
            # The response might contain markdown ```json ... ```
            # Use regex to extract JSON from markdown code blocks
            json_match = re.search(
                r"```(?:json)?\s*\n?(.*?)\n?```", rating_text, re.DOTALL
            )
            if json_match:
                rating_text = json_match.group(1)

            rating_json = json.loads(rating_text)

            # Language Quality - Preserve justifications and scores
            lang_quality = rating_json.get("language_quality", {})
            if lang_quality:
                naturalness = lang_quality.get("naturalness", {})
                fluency = lang_quality.get("fluency", {})
                clarity = lang_quality.get("clarity", {})

                naturalness_score = naturalness.get("score", 0)
                fluency_score = fluency.get("score", 0)
                clarity_score = clarity.get("score", 0)

                scores = [
                    s
                    for s in [naturalness_score, fluency_score, clarity_score]
                    if s > 0
                ]
                if scores:
                    avg_lang_score = sum(scores) / len(scores)
                    ratings["language_quality"] = {
                        "naturalness": {
                            "score": naturalness_score,
                            "justification": naturalness.get("justification", ""),
                        },
                        "fluency": {
                            "score": fluency_score,
                            "justification": fluency.get("justification", ""),
                        },
                        "clarity": {
                            "score": clarity_score,
                            "justification": clarity.get("justification", ""),
                        },
                        "average_score": round(avg_lang_score, 2),
                    }

            # Action Quality - Preserve justification
            action_quality = rating_json.get("action_quality", {})
            if action_quality and "score" in action_quality:
                ratings["action_quality"] = {
                    "score": action_quality["score"],
                    "justification": action_quality.get("justification", ""),
                }

            # Recommendation Quality - Preserve all details
            rec_quality_data = rating_json.get("recommendation_quality", {})
            contains_rec = rec_quality_data.get("contains_recommendation", "No")

            if contains_rec.lower() == "yes":
                rec_quality = {"contains_recommendation": True}
                obj_score_data = rec_quality_data.get("objective_score", {})
                obj_score = obj_score_data.get("score") if obj_score_data else None

                if obj_score is not None:
                    rec_quality["objective_score"] = {
                        "score": obj_score,
                        "justification": obj_score_data.get("justification", ""),
                    }

                    # Parse subjective modifiers with justifications
                    modifiers = rec_quality_data.get("subjective_modifiers", [])
                    modifier_details = []
                    modifier_scores = []

                    for mod in modifiers:
                        if mod and "score" in mod:
                            modifier_scores.append(mod.get("score", 0))
                            modifier_details.append(
                                {
                                    "score": mod.get("score", 0),
                                    "justification": mod.get("justification", ""),
                                }
                            )

                    rec_quality["subjective_modifiers"] = modifier_details
                    rec_quality["final_score"] = obj_score + sum(modifier_scores)

                ratings["recommendation_quality"] = rec_quality
            else:
                ratings["recommendation_quality"] = {"contains_recommendation": False}

        except (json.JSONDecodeError, AttributeError, ValueError, KeyError) as e:
            print(f"Error parsing ratings: {e}\nResponse was:\n{rating_text}")

        return ratings

    def get_rating_summary(self) -> dict[str, any]:
        """
        Make an average summary of all ratings for easier interpretation.

        Args:
            ratings: Dictionary containing parsed ratings

        Returns:
            str: Formatted summary of all ratings
        """
        ratings_list = [
            msg.get("internal_state", {})
            for msg in self.dialogue_history
            if msg.get("role") == "user" and "internal_state" in msg
        ]

        avg_ratings = {}
        count = len(ratings_list)
        if count == 0:
            return {}

        # Track counts for each rating type
        lq_count = 0
        aq_count = 0
        rq_count = 0

        # Aggregate ratings
        for ratings in ratings_list:
            # Language Quality
            if "language_quality" in ratings:
                lq = ratings["language_quality"]
                if "language_quality" not in avg_ratings:
                    avg_ratings["language_quality"] = {
                        "naturalness": 0,
                        "fluency": 0,
                        "clarity": 0,
                    }
                avg_ratings["language_quality"]["naturalness"] += lq.get(
                    "naturalness", {}
                ).get("score", 0)
                avg_ratings["language_quality"]["fluency"] += lq.get("fluency", {}).get(
                    "score", 0
                )
                avg_ratings["language_quality"]["clarity"] += lq.get("clarity", {}).get(
                    "score", 0
                )
                lq_count += 1

            # Action Quality
            if "action_quality" in ratings:
                aq = ratings["action_quality"]
                if "action_quality" not in avg_ratings:
                    avg_ratings["action_quality"] = 0
                avg_ratings["action_quality"] += aq.get("score", 0)
                aq_count += 1

            # Recommendation Quality
            if "recommendation_quality" in ratings:
                rq = ratings["recommendation_quality"]
                if rq.get("contains_recommendation"):
                    if "recommendation_quality" not in avg_ratings:
                        avg_ratings["recommendation_quality"] = 0
                    avg_ratings["recommendation_quality"] += rq.get("final_score", 0)
                    rq_count += 1

        # Calculate averages
        if "language_quality" in avg_ratings and lq_count > 0:
            avg_ratings["language_quality"]["naturalness"] /= lq_count
            avg_ratings["language_quality"]["fluency"] /= lq_count
            avg_ratings["language_quality"]["clarity"] /= lq_count
            avg_ratings["language_quality"]["average_score"] = (
                avg_ratings["language_quality"]["naturalness"]
                + avg_ratings["language_quality"]["fluency"]
                + avg_ratings["language_quality"]["clarity"]
            ) / 3

        if "action_quality" in avg_ratings and aq_count > 0:
            avg_ratings["action_quality"] /= aq_count

        if "recommendation_quality" in avg_ratings and rq_count > 0:
            avg_ratings["recommendation_quality"] /= rq_count
        return avg_ratings

    def _convert_ratings_to_description(self, ratings):
        """
        Convert numerical ratings to descriptive text for better LLM understanding.

        Args:
            ratings: Dictionary containing parsed ratings

        Returns:
            str: Human-readable description of satisfaction levels
        """
        if not ratings:
            return "No ratings available for the last message."

        descriptions = []

        # Language Quality
        if "language_quality" in ratings:
            lq = ratings["language_quality"]
            avg_score = lq.get("average_score", 0)

            if avg_score >= 4.5:
                lang_level = "excellent - very natural and clear"
            elif avg_score >= 3.5:
                lang_level = "good - mostly natural and understandable"
            elif avg_score >= 2.5:
                lang_level = "acceptable - somewhat clear but could be better"
            elif avg_score >= 1.5:
                lang_level = "poor - unclear or unnatural"
            else:
                lang_level = "very poor - confusing and hard to understand"

            descriptions.append(
                f"Language quality is {lang_level} (score: {avg_score:.1f}/5)"
            )

        # Action Quality
        if "action_quality" in ratings:
            aq_score = ratings["action_quality"].get("score", 0)

            if aq_score >= 4.5:
                action_level = "very appropriate - the agent understood your intent perfectly and took the right action"
            elif aq_score >= 3.5:
                action_level = "mostly appropriate - the agent generally understood what you wanted"
            elif aq_score >= 2.5:
                action_level = (
                    "somewhat appropriate - the agent partially understood your needs"
                )
            elif aq_score >= 1.5:
                action_level = "inappropriate - the agent misunderstood your intent"
            else:
                action_level = (
                    "very inappropriate - the agent completely missed what you wanted"
                )

            descriptions.append(
                f"The agent's action was {action_level} (score: {aq_score}/5)"
            )

        # Recommendation Quality
        if "recommendation_quality" in ratings:
            rq = ratings["recommendation_quality"]
            if rq.get("contains_recommendation"):
                final_score = rq.get("final_score", 0)

                if final_score >= 4.5:
                    rec_level = "excellent - the recommendations match your preferences very well"
                elif final_score >= 3.5:
                    rec_level = "good - the recommendations are mostly aligned with what you want"
                elif final_score >= 2.5:
                    rec_level = "acceptable - the recommendations are somewhat relevant but could be better"
                elif final_score >= 1.5:
                    rec_level = (
                        "poor - the recommendations don't match your preferences well"
                    )
                else:
                    rec_level = (
                        "very poor - the recommendations are completely unsuitable"
                    )

                descriptions.append(
                    f"Recommendation quality is {rec_level} (score: {final_score:.1f}/5)"
                )

                # Add subjective modifier insights
                modifiers = rq.get("subjective_modifiers", [])
                if modifiers:
                    modifier_notes = []
                    for mod in modifiers:
                        if isinstance(mod, dict):
                            justification = mod.get("justification", "")
                            if justification:
                                modifier_notes.append(justification)

                    if modifier_notes:
                        descriptions.append(
                            f"Additional considerations: {'; '.join(modifier_notes)}"
                        )
            else:
                descriptions.append(
                    "No product recommendations were provided in this message"
                )

        # Overall satisfaction
        if "recommendation_quality" in ratings and ratings[
            "recommendation_quality"
        ].get("contains_recommendation"):
            final_score = ratings["recommendation_quality"].get("final_score", 0)
            if final_score >= 4:
                overall = "You feel quite satisfied with this response."
            elif final_score >= 3:
                overall = "You feel moderately satisfied, though there's room for improvement."
            elif final_score >= 2:
                overall = "You feel somewhat disappointed with this response."
            else:
                overall = "You feel quite dissatisfied with this response."
            descriptions.append(overall)
        elif "action_quality" in ratings:
            aq_score = ratings["action_quality"].get("score", 0)
            if aq_score >= 4:
                overall = "You feel the agent is handling the conversation well."
            elif aq_score >= 3:
                overall = "You feel the conversation is going okay."
            else:
                overall = "You feel the agent is not understanding you well."
            descriptions.append(overall)

        return "\n".join(descriptions)

    def select_actions(self, internal_state):
        """
        Select appropriate user actions based on profile, dialogue history, and ratings.

        Args:
            internal_state: Dictionary containing internal state information including ratings

        Returns:
            list: Selected action names
        """
        if "decision" in internal_state:
            internal_state_str = json.dumps(internal_state, indent=2)
        else:
            internal_state_str = self._convert_ratings_to_description(internal_state)

        messages = [
            {"role": "system", "content": ACTION_SELECTION_SYS},
            {
                "role": "user",
                "content": ACTION_SELECTION_USER.format(
                    profile=json.dumps(self.profile, indent=2),
                    dialogue_history=format_dialogue_history(self.dialogue_history),
                    internal_state=internal_state_str,
                ),
            },
        ]

        response_text = self.llm_client.generate(messages)
        return self._parse_actions(response_text)

    def _parse_actions(self, action_text):
        """
        Parse selected actions from LLM response.

        Args:
            action_text: Raw text response from LLM

        Returns:
            list: List of selected action names
        """
        try:
            # Extract JSON from markdown code blocks if present
            json_match = re.search(
                r"```(?:json)?\s*\n?(.*?)\n?```", action_text, re.DOTALL
            )
            if json_match:
                action_text = json_match.group(1)

            action_json = json.loads(action_text)
            actions = action_json.get("actions", [])

            # Validate actions
            valid_actions = {
                "request_recommendation",
                "clarify_preference",
                "provide_feedback",
                "inquire_attribute",
                "end_conversation",
            }

            # Filter to only valid actions
            actions = [a for a in actions if a in valid_actions]

            return actions if actions else ["clarify_preference"]  # Default action

        except (json.JSONDecodeError, AttributeError, ValueError, KeyError) as e:
            print(f"Error parsing actions: {e}\nResponse was:\n{action_text}")
            # Return default action if parsing fails
            return ["clarify_preference"]

    def generate_response(self, internal_state, actions):
        """
        Generate personalized user response based on profile, internal state, and selected actions.

        Args:
            internal_state: Dictionary containing ratings or decision module output
            actions: List of selected action names

        Returns:
            str: Generated user response
        """
        if "decision" in internal_state:
            internal_state_str = json.dumps(internal_state, indent=2)
        else:
            internal_state_str = self._convert_ratings_to_description(internal_state)

        messages = [
            {"role": "system", "content": RESPONSE_GENERATION_SYS},
            {
                "role": "user",
                "content": RESPONSE_GENERATION_USER.format(
                    profile=json.dumps(self.profile, indent=2),
                    dialogue_history=format_dialogue_history(self.dialogue_history),
                    internal_state=internal_state_str,
                    actions=json.dumps(actions),
                ),
            },
        ]

        response_text = self.llm_client.generate(messages)

        # Clean up any JSON formatting if present
        response_text = response_text.strip()
        if response_text.startswith('"') and response_text.endswith('"'):
            response_text = response_text[1:-1]

        return response_text

    def refine_response(self, response, actions):
        """
        Refine the generated response to ensure it aligns with all constraints.

        Args:
            response: Initially generated response
            actions: List of selected action names

        Returns:
            str: Refined response
        """
        messages = [
            {"role": "system", "content": RESPONSE_REFINEMENT_SYS},
            {
                "role": "user",
                "content": RESPONSE_REFINEMENT_USER.format(
                    profile=json.dumps(self.profile, indent=2),
                    response=response,
                    actions=json.dumps(actions),
                ),
            },
        ]

        response_text = self.llm_client.generate(messages)

        try:
            # Extract JSON from markdown code blocks if present

            start = response_text.find("{")
            end = response_text.rfind("}")
            response_text = (
                response_text[start : end + 1] if start != -1 and end != -1 else "{}"
            )

            refinement_json = json.loads(response_text)
            refined = refinement_json.get("refined_response", response)

            return refined

        except (json.JSONDecodeError, AttributeError, ValueError, KeyError) as e:
            print(f"Error parsing refinement: {e}\nResponse was:\n{response_text}")
            # Return original response if refinement fails
            return response

    def get_status(self):
        """Return user's status dict."""
        return {
            "purchased": self.purchased,
            "end_conversation": self.end_conversation,
        }

    def gather_internal_state(self):
        """Gather internal state for analysis."""
        return self.dialogue_history[-1] if self.dialogue_history else {}

    def reset(self):
        """Reset the user agent's state for a new conversation."""
        self.dialogue_history = []
        self.profile = {}
        self.purchased = False
        self.end_conversation = False
