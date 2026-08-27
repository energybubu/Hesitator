import json
import re

from src.tool.api_calls import LLMClient
from src.user_agent.base_user_agent import UserAgent
from src.user_agent.module.decision import DecisionModule
from src.user_agent.usersimcrs.prompt import (
    INITIALIZATION_AGENDA_SYS,
    INITIALIZATION_AGENDA_USER,
    INTERACTION_SYS,
    INTERACTION_USER,
    SALES_UTTERANCE_TO_ACTION,
    USER_ACTION_TO_UTTERANCE,
)
from src.util import format_dialogue_history
from src.var import ServerConfig


class UserSimCRS(UserAgent):
    def __init__(self, config: ServerConfig):
        self.dialogue_history = []
        self.action_history = []
        self.profile = {}
        self.agenda = []
        self.purchased = False
        self.end_conversation = False
        self.llm_client = LLMClient(config)
        # Optional decision module for hesitation-aware decision making
        self.use_decision_module = config.use_decision_module
        if self.use_decision_module:
            self.decision_module = DecisionModule(
                llm_client=self.llm_client, ablation_mode=config.ablation_mode
            )

    def _parse_json_with_retry(self, messages, max_retries=3):
        """Helper function to generate content and parse JSON with retries."""
        for attempt in range(max_retries):
            content = self.llm_client.generate(messages)
            clean_content = re.sub(r"```json\s*|\s*```", "", content).strip()
            try:
                data = json.loads(clean_content)
                return data
            except json.JSONDecodeError:
                print(
                    f"JSON parsing failed (Attempt {attempt + 1}/{max_retries}). Retrying..."
                )
                if attempt == max_retries - 1:
                    print(f"Failed to parse JSON after {max_retries} attempts.")
                    print(f"Final failed content:\n{content}")
                    raise
        return None

    def fit(self, profile):
        """Reset the user agent's state for a new conversation."""
        self.profile = profile
        messages = [
            {"role": "system", "content": INITIALIZATION_AGENDA_SYS},
            {
                "role": "user",
                "content": INITIALIZATION_AGENDA_USER.format(
                    profile=json.dumps(self.profile, indent=2)
                ),
            },
        ]
        try:
            self.agenda = self._parse_json_with_retry(messages, max_retries=3)
        except Exception as e:
            print(f"Error initializing agenda: {e}")
            self.agenda = []

        print(f"====================== user profile ======================")
        print(f"{self.profile}\n")
        print(f"==================== initialized agenda ====================")
        print(f"{self.agenda}\n")

    def get_initial_message(self):
        """Return the initial message from the user to start the conversation."""
        if not self.agenda:
            print("agenda is empty!")
        initial_acts = self.agenda.pop(0)
        messages = [
            {
                "role": "user",
                "content": USER_ACTION_TO_UTTERANCE.format(dialogue_acts=initial_acts),
            },
        ]
        content = self.llm_client.generate(messages)
        print(f"==================== user initial message ====================")
        print(f"==action:==\n{initial_acts}\n==message:==\n{content}\n")
        self.action_history.append({"role": "user", "content": initial_acts})
        self.dialogue_history.append({"role": "user", "content": content})

        print(f"====================== updated agenda ======================")
        print(f"{self.agenda}\n")
        return content

    def process_turn(self, sales_msg):
        """
        Process the sales agent's message and return the user's response.
        Update internal state.
        """
        messages = [
            {
                "role": "user",
                "content": SALES_UTTERANCE_TO_ACTION.format(
                    utterance=sales_msg,
                ),
            },
        ]
        content = self.llm_client.generate(messages)
        print(f"====================== sales turn ======================")
        print(f"==message:==\n{sales_msg}\n==action:==\n{content}\n")
        self.dialogue_history.append({"role": "assistant", "content": sales_msg})
        self.action_history.append({"role": "assistant", "content": content})

        messages = [
            {"role": "system", "content": INTERACTION_SYS},
            {
                "role": "user",
                "content": INTERACTION_USER.format(
                    profile=json.dumps(self.profile, indent=2),
                    # dialogue_history=format_dialogue_history(self.action_history),
                    dialogue_history=format_dialogue_history(self.dialogue_history),
                    sales_act=content,  # sales's last action
                    sales_msg=sales_msg,  # sales's last message
                    agenda=self.agenda,
                ),
            },
        ]
        try:
            data = self._parse_json_with_retry(messages, max_retries=3)
        except Exception as e:
            print("JSON parsing failed -> Using default action")
            data = {
                "executed_actions": ['INQ(FEATURE="warranty")'],
                "remaining_agenda": self.agenda,
            }

        executed_actions = data.get("executed_actions", [])
        self.agenda = data.get("remaining_agenda", [])

        # Decision module intercept: override LLM's purchase/end decisions
        if self.use_decision_module and self._has_recommendation(content):
            executed_actions, self.agenda = self._apply_decision_override(
                executed_actions, self.agenda, sales_msg
            )

        messages = [
            {
                "role": "user",
                "content": USER_ACTION_TO_UTTERANCE.format(
                    dialogue_acts=executed_actions,
                ),
            },
        ]
        content = self.llm_client.generate(messages)
        print(f"====================== user turn ======================")
        print(f"==reason:==\n{data.get('reason', [])}\n")
        print(f"==action:==\n{executed_actions}\n==message:==\n{content}\n")
        self.dialogue_history.append({"role": "user", "content": content})
        self.action_history.append({"role": "user", "content": executed_actions})

        print(f"====================== updated agenda ======================")
        print(f"{self.agenda}\n")

        if not self.agenda:
            print(f"====================== Action History ======================")
            print(f"{format_dialogue_history(self.action_history)}\n")
            print(f"====================== Dialogue History ======================")
            print(f"{format_dialogue_history(self.dialogue_history)}\n")
            for action in executed_actions:
                if action.startswith("END"):
                    self.end_conversation = True
                    if 'PRODUCT="NULL"' in action:
                        self.purchased = False
                        print("No Buy!")
                    else:
                        self.purchased = True
                        print(f"Buy it!")

        return content

    @staticmethod
    def _has_recommendation(sales_act: str) -> bool:
        """Check if the sales agent's action contains a recommendation."""
        return "REC(" in sales_act

    def _apply_decision_override(
        self, executed_actions: list[str], agenda: list[str], sales_msg: str
    ) -> tuple[list[str], list[str]]:
        """
        Use DecisionModule to override LLM's purchase/end decisions.

        When the sales agent makes a recommendation, the DecisionModule evaluates
        item quality (WADD) and choice overload (hesitation) to produce one of:
          - purchase: force END(PRODUCT="..."), clear agenda
          - reject:   strip any END actions, keep LLM's other actions
          - hesitate:  strip any END actions, inject HES action

        Returns:
            (overridden_actions, updated_agenda)
        """
        decision = self.decision_module.make_decision(self.profile, sales_msg)
        self.dialogue_history[-1]["decision"] = decision
        verdict = decision["decision"]
        print(f"====================== decision module ======================")
        print(json.dumps(decision, indent=2))

        if verdict == "purchase":
            selected = decision["item_selector"].get("selected_item", "NULL")
            return [
                f'END(PRODUCT="{selected}")',
                "OTH()",
            ], []

        # For reject / hesitate: strip any END actions the LLM may have produced
        non_end_actions = [a for a in executed_actions if not a.startswith("END")]

        if verdict == "hesitate":
            rationale = decision.get("rationale", "feeling uncertain")
            hes_action = f'HES(REASON="{rationale}")'
            non_end_actions = [hes_action] + non_end_actions

        # Ensure agenda still contains END so the conversation can finish later
        if not any(a.startswith("END") for a in agenda):
            agenda = agenda + ["END"]

        # Guarantee at least one action
        if not non_end_actions:
            non_end_actions = ['INQ(FEATURE="details")']

        return non_end_actions, agenda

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
        self.action_history = []
        self.profile = {}
        self.agenda = []
        self.purchased = False
        self.end_conversation = False
