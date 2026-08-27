import json
import re

from langchain_core.output_parsers import (
    PydanticOutputParser,
)

from src.tool.api_calls import LLMClient
from src.user_agent.base_user_agent import UserAgent
from src.user_agent.hesitator.prompt import (
    ACTION_SELECTION_SYS,
    ACTION_SELECTION_USER,
    RESPONSE_GENERATION_SYS,
    RESPONSE_GENERATION_USER,
    RESPONSE_REFINEMENT_SYS,
    RESPONSE_REFINEMENT_USER,
    SELECT_ACTION_AND_RESPONSE_SYS,
    SELECT_ACTION_AND_RESPONSE_USER,
)
from src.user_agent.hesitator.schema import (
    ActionResponseSchema,
    RefinedResponseSchema,
)
from src.user_agent.module.decision import DecisionModule
from src.user_agent.module.decision.prompt import PERSONA_BLOCK
from src.util import format_dialogue_history
from src.var import ServerConfig


class ResponseModule:
    """Generate the customer response."""

    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def get_initial_message(self, profile) -> str:
        messages = [
            {
                "role": "user",
                "content": f"Based on the profile, generate an initial message to start a conversation with the sales agent. You can greet the agent and express your current needs. Align your speaking style with your personality.\n[User Profile]\n{profile}",
            }
        ]
        content = self.llm_client.generate(messages)
        return content

    def select_action_and_response(
        self, profile, dialogue_history, decision
    ) -> dict[str, str | list]:
        parser = PydanticOutputParser(pydantic_object=ActionResponseSchema)

        messages = [
            {
                "role": "system",
                "content": SELECT_ACTION_AND_RESPONSE_SYS.format(
                    persona_block=PERSONA_BLOCK.format(
                        profile=json.dumps(profile, indent=2)
                    ),
                    format_instructions=parser.get_format_instructions(),
                ),
            },
            {
                "role": "user",
                "content": SELECT_ACTION_AND_RESPONSE_USER.format(
                    dialogue_history=format_dialogue_history(dialogue_history),
                    decision=decision,
                ),
            },
        ]

        return self.llm_client.structured_generate(
            messages, parser, schema=ActionResponseSchema
        )

    def refine_response(self, profile, response, actions) -> str:
        """
        Refine the generated response to ensure it aligns with all constraints.

        Args:
            response: Initially generated response
            actions: List of selected action names

        Returns:
            str: Refined response
        """
        parser = PydanticOutputParser(pydantic_object=RefinedResponseSchema)

        messages = [
            {
                "role": "system",
                "content": RESPONSE_REFINEMENT_SYS.format(
                    persona_block=PERSONA_BLOCK.format(
                        profile=json.dumps(profile, indent=2)
                    ),
                    format_instructions=parser.get_format_instructions(),
                ),
            },
            {
                "role": "user",
                "content": RESPONSE_REFINEMENT_USER.format(
                    response=response,
                    actions=json.dumps(actions),
                ),
            },
        ]

        result = self.llm_client.structured_generate(
            messages, parser, schema=RefinedResponseSchema
        )

        return result.get("refined_response", response)


class Hesitator(UserAgent):
    """Implement User Agent with hesitation behavior."""

    def __init__(self, config: ServerConfig):
        self.dialogue_history = []
        self.profile = {}
        self.purchased = False
        self.end_conversation = False
        self.llm_client = LLMClient(config, use_host=config.user_agent_use_host)
        self.decision_module = DecisionModule(
            llm_client=self.llm_client,
            ablation_mode=config.ablation_mode,
        )
        self.response_module = ResponseModule(self.llm_client)

    def fit(self, profile):
        """Reset the user agent's state for a new conversation."""
        self.profile = profile

    def get_initial_message(self):
        """Return the initial message from the user to start the conversation."""
        return self.response_module.get_initial_message(self.profile)

    def process_turn(self, sales_msg):
        """
        Process the sales agent's message and return the user's response.
        Update internal state.
        """
        self.dialogue_history.append({"role": "assistant", "content": sales_msg})
        self.dialogue_history.append({"role": "user"})

        # Step 1: Make a decision
        decision = self.decision_module.make_decision(self.profile, sales_msg)
        self.dialogue_history[-1]["decision"] = decision
        if decision["decision"] == "purchase":
            self.purchased = True
            self.end_conversation = True
            response = "I have decided to make a purchase. Thank you for your help!"
            self.dialogue_history[-1]["content"] = response
            return response

        # Step 2: Select actions and generate response
        """one step version"""
        # response = self.response_module.select_action_and_response(
        #     self.profile, self.dialogue_history, decision
        # )
        # self.dialogue_history[-1]["actions"] = response["actions"]
        # self.dialogue_history[-1]["content"] = response["response"]
        # # Check if user decided to end conversation
        # if "end_conversation" in response["actions"]:
        #     self.end_conversation = True
        # return response["response"]

        """two step version"""
        actions = self.select_actions(decision)
        response = self.generate_response(decision, actions)
        self.dialogue_history[-1]["actions"] = actions
        self.dialogue_history[-1]["content"] = response
        print("========User Selected Actions========")
        print(actions, response)
        print(json.dumps(response, indent=2))
        if "end_conversation" in actions:
            self.end_conversation = True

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

    """Below are methods for independently selecting actions and generating responses."""

    def select_actions(self, decision) -> list[str]:
        """
        Select appropriate user actions based on profile, dialogue history, and ratings.

        Args:
            ratings: Dictionary containing satisfaction ratings

        Returns:
            list: Selected action names
        """
        messages = [
            {
                "role": "system",
                "content": ACTION_SELECTION_SYS.format(
                    persona_block=PERSONA_BLOCK.format(
                        profile=json.dumps(self.profile, indent=2)
                    ),
                ),
            },
            {
                "role": "user",
                "content": ACTION_SELECTION_USER.format(
                    dialogue_history=format_dialogue_history(self.dialogue_history),
                    decision=json.dumps(decision, indent=2),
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

    def generate_response(self, decision, actions):
        """
        Generate personalized user response based on profile, ratings, and selected actions.

        Args:
            ratings: Dictionary containing satisfaction ratings
            actions: List of selected action names

        Returns:
            str: Generated user response
        """
        messages = [
            {
                "role": "system",
                "content": RESPONSE_GENERATION_SYS.format(
                    persona_block=PERSONA_BLOCK.format(
                        profile=json.dumps(self.profile, indent=2)
                    ),
                ),
            },
            {
                "role": "user",
                "content": RESPONSE_GENERATION_USER.format(
                    dialogue_history=format_dialogue_history(self.dialogue_history),
                    decision=json.dumps(decision, indent=2),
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
