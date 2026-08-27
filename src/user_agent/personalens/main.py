import json

from src.tool.api_calls import LLMClient
from src.user_agent.base_user_agent import UserAgent
from src.user_agent.module.decision import DecisionModule
from src.user_agent.personalens.prompt import (
    DECISION_OVERRIDE_PROMPT,
    INITIAL_QUERY_PROMPT,
    RESPONSE_GENERATION_PROMPT,
)
from src.util import format_dialogue_history
from src.var import ServerConfig


class PersonaLens(UserAgent):
    def __init__(self, config: ServerConfig):
        self.dialogue_history = []
        self.profile = {}
        self.purchased = False
        self.end_conversation = False
        self.llm_client = LLMClient(config)
        # Optional decision module for hesitation-aware decision making
        self.use_decision_module = config.use_decision_module
        if self.use_decision_module:
            self.decision_module = DecisionModule(
                llm_client=self.llm_client, ablation_mode=config.ablation_mode
            )

    def fit(self, profile):
        """Fit the user agent with the given user profile."""
        self.profile = profile

    def get_initial_message(self):
        """Return the initial message from the user to start the conversation."""
        print("======", "Initial Message Generation", "=======")

        messages = [
            {
                "role": "user",
                "content": INITIAL_QUERY_PROMPT.format(
                    user_profile=self.profile,
                ),
            }
        ]
        user_response = self.llm_client.generate(messages)
        self.dialogue_history.append({"role": "user", "content": user_response})
        return user_response

    def process_turn(self, sales_msg):
        """
        Process the sales agent's message and return the user's response.
        Update internal state.
        """
        self.dialogue_history.append({"role": "assistant", "content": sales_msg})
        messages = [
            {
                "role": "user",
                "content": RESPONSE_GENERATION_PROMPT.format(
                    user_profile=self.profile,
                    dialogue_history=format_dialogue_history(self.dialogue_history),
                    sales_msg=sales_msg,
                ),
            }
        ]
        user_response = self.llm_client.generate(messages)

        # Decision module intercept
        if self.use_decision_module:
            user_response = self._apply_decision_override(user_response, sales_msg)

        if "TERMINATE" in user_response:
            print("TERMINATE !!!!!\n")
            self.end_conversation = True
            self.purchased = True
            user_response = user_response.replace("TERMINATE", "").strip()

        self.dialogue_history.append({"role": "user", "content": user_response})
        return user_response

    def _apply_decision_override(self, user_response: str, sales_msg: str) -> str:
        """
        Use DecisionModule to override the LLM's purchase decision.

        Called after the LLM generates its initial response. The DecisionModule
        evaluates item quality (WADD) and choice overload (hesitation) to decide:
          - purchase: ensure TERMINATE is in the response
          - reject:   strip TERMINATE, keep the LLM's response as-is
          - hesitate:  strip TERMINATE, re-generate with hesitation context

        Only intervenes when the sales agent actually made recommendations.
        """
        decision = self.decision_module.make_decision(self.profile, sales_msg)
        self.dialogue_history[-1]["decision"] = decision
        has_recommendations = decision["item_selector"].get(
            "contain_recommendations", False
        )
        verdict = decision["decision"]
        print("====================== decision module ======================")
        print(json.dumps(decision, indent=2))

        # If no recommendations were made, don't intervene
        if not has_recommendations:
            return user_response

        if verdict == "purchase":
            # Ensure TERMINATE is present
            if "TERMINATE" not in user_response:
                user_response = self._regenerate_response(
                    sales_msg,
                    decision_context="You have decided to purchase. You are satisfied with the recommendation.",
                    mindset_instruction="Express satisfaction and acceptance. End with 'TERMINATE'.",
                )
                if "TERMINATE" not in user_response:
                    user_response += " TERMINATE"
            return user_response

        if verdict == "hesitate":
            rationale = decision.get("rationale", "feeling uncertain about the options")
            # Always re-generate to express hesitation naturally
            user_response = self._regenerate_response(
                sales_msg,
                decision_context=f"You are hesitating. {rationale}",
                mindset_instruction="Express your hesitation and concerns. Ask for more info or narrower options.",
            )
            # Safety: strip TERMINATE in case LLM ignores instruction
            return user_response.replace("TERMINATE", "").strip()

        # verdict == "reject"
        if "TERMINATE" in user_response:
            rationale = decision.get("rationale", "")
            user_response = self._regenerate_response(
                sales_msg,
                decision_context=f"You are not satisfied with the recommendation. {rationale}",
                mindset_instruction="Politely express dissatisfaction and explain what doesn't match your needs.",
            )
            return user_response.replace("TERMINATE", "").strip()

        return user_response

    def _regenerate_response(
        self, sales_msg: str, decision_context: str, mindset_instruction: str
    ) -> str:
        """Re-generate user response with decision context override."""
        messages = [
            {
                "role": "user",
                "content": DECISION_OVERRIDE_PROMPT.format(
                    user_profile=self.profile,
                    dialogue_history=format_dialogue_history(self.dialogue_history),
                    sales_msg=sales_msg,
                    decision_context=decision_context,
                    mindset_instruction=mindset_instruction,
                ),
            }
        ]
        return self.llm_client.generate(messages)

    def get_status(self):
        """Return the current status of the user agent."""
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
