import json
from typing import Any, List

from langchain_core.output_parsers import (
    PydanticOutputParser,
)
from pydantic import BaseModel, Field

from src.sales_agent.csi.prompt import (
    ACTION_PLANNING_SYS,
    ACTION_PLANNING_USER,
    CS_RESPONSE_SYS,
    CS_RESPONSE_USER,
    GENERAL_RESPONSE_SYS,
    GENERAL_RESPONSE_USER,
    PB_RESPONSE_SYS,
    PB_RESPONSE_USER,
    PER_STRATEGY_SYS,
    PER_STRATEGY_USER,
    PRESENTATION_FORMAT,
    SUG_RESPONSE_SYS,
    SUG_RESPONSE_USER,
)
from src.tool.api_calls import EmbeddingClient, LLMClient
from src.tool.category_tree import AmazonCategoryTree
from src.tool.retriever import Retriever
from src.util import filter_item_information, format_dialogue_history
from src.var import ServerConfig


class UserProfile:
    """Maintains structured user profile across conversation turns."""

    def __init__(self, domain, tree) -> None:
        self.preference: str = ""
        self.category_path: list[str] = [domain]
        self.personality: dict[str, str] = {}
        self.expected_price_range: list[float] = [0.0, 0.0]
        self.tree = tree

    def update(self, profile_data: dict[str, Any]) -> None:
        """Update profile with new information from inference."""
        if "Preference" in profile_data:
            self.preference = profile_data["Preference"]
        if "Category_Path" in profile_data:
            self._process_path(profile_data["Category_Path"])
        if "Personality" in profile_data:
            self.personality = profile_data["Personality"]
        if "Expected_Price_Range" in profile_data:
            self.expected_price_range = profile_data["Expected_Price_Range"]

        # print("======", "Updated User Profile", "=======")
        # print(self.to_dict())

    def _process_path(self, path: list[str]) -> list[str]:
        # Validate path with category tree
        if not path:
            return
        new_path = [self.tree.domain]
        node = self.tree.tree
        for subpath in path[1:]:
            if subpath in node.children:
                new_path.append(subpath)
                node = node.children[subpath]
            else:
                break  # Invalid path; keep existing
        if len(new_path) > len(self.category_path):
            self.category_path = new_path

    def to_dict(self) -> dict[str, Any]:
        """Export profile as dictionary."""
        return {
            "Preference": self.preference,
            "Category_Path": self.category_path,
            "Personality": self.personality,
            "Expected_Price_Range": self.expected_price_range,
        }


class ProfileSchema(BaseModel):
    Preference: str = Field(
        default="",
        description="The Seeker's style, preferences, and any additional requirements.",
    )
    Category_Path: List[str] = Field(
        default=[],
        description="The category_path based on the Seeker's response. If not specified, the most relevant subcategory based on their needs.",
        alias="Category_Path",
    )
    Personality: str = Field(
        default="",
        description="Inferred personality, communication tendency, and current focus.",
    )
    Expected_Price_Range: List[float] = Field(
        default=[0.0, 0.0],
        description="Expected_price_range [minimum, maximum].",
        alias="Expected_Price_Range",
    )
    Selected_Item_ID: str = Field(
        default="",
        description="The ID of the specific item the Seeker is interested in.",
        alias="Selected_Item_ID",
    )

    class Config:
        populate_by_name = True


class ActionPlanningSchema(BaseModel):
    Thoughts: str = Field(
        default="",
        description="Analysis of the Seeker's current requirements and reasoning for the action.",
    )
    Profile: ProfileSchema = Field(
        default_factory=ProfileSchema,
        description="Updated Seeker profile with new relevant information.",
    )
    Action: str = Field(
        default="",
        description="The next action to take: Preference Probing, Suggestion, or Persuasion.",
    )


class InferenceEngine:
    """Process user message and generate structured output."""

    def __init__(self, domain: str, llm_client: LLMClient) -> None:
        self.domain = domain
        self.llm_client = llm_client
        self.parser = PydanticOutputParser(pydantic_object=ActionPlanningSchema)

    def process_message(
        self,
        current_profile: dict[str, Any],
        dialogue_history: list[dict[str, str]],
    ) -> dict[str, Any]:
        """Process user message and return structured inference output."""
        current_profile = json.dumps(current_profile)
        messages = [
            {
                "role": "system",
                "content": ACTION_PLANNING_SYS.format(
                    format_instructions=self.parser.get_format_instructions()
                ),
            },
            {
                "role": "user",
                "content": ACTION_PLANNING_USER.format(
                    identified_profile=current_profile,
                    dialogue_history=dialogue_history,
                ),
            },
        ]

        return self.llm_client.structured_generate(
            messages, self.parser, schema=ActionPlanningSchema
        )


class SuggestionSchema(BaseModel):
    response: str = Field(default="", description="Generated suggestion response.")
    recommended_items: List[str] = Field(
        default=[], description="List of recommended item parent_asin."
    )


class PersuasionSchema(BaseModel):
    strategy: str = Field(default="", description="Chosen persuasion strategy.")
    response: str = Field(
        default="",
        description="Generate Persuasion statement for <Selected Item> and <Candidate Item>",
    )
    persuasive_items: List[str] = Field(
        default=[], description="List of chosen persuasive item parent_asin."
    )


def get_items_by_parent_asins(
    retrieved_items: List[dict[str, Any]], parent_asins: List[str]
) -> List[dict[str, Any]]:
    """Get items by parent ASINs from retrieved items."""
    parent_asin_set = set(parent_asins)
    print(
        f"EEEEEExtract {
            len(
                [
                    item
                    for item in retrieved_items
                    if item.get('parent_asin') in parent_asin_set
                ]
            )
        } items"
    )
    return [
        item for item in retrieved_items if item.get("parent_asin") in parent_asin_set
    ]


class CSI:
    """Main CSI-style conversational sales agent."""

    def __init__(
        self, server_config: "ServerConfig", exp_config="ExperimentConfig"
    ) -> None:
        self.domain = exp_config.domain
        self.tree = AmazonCategoryTree(domain=exp_config.domain)
        self.user_profile = UserProfile(domain=exp_config.domain, tree=self.tree)
        self.llm_client = LLMClient(
            server_config, use_host=server_config.sales_agent_use_host
        )
        self.inference_engine = InferenceEngine(exp_config.domain, self.llm_client)
        embedding_client = EmbeddingClient(
            emb_api_base_url=server_config.emb_api_base_url,
            emb_model_name=server_config.model.emb_model_name,
        )
        self.retriever = Retriever(
            domain=exp_config.domain,
            model=server_config.model.emb_model_name,
            retrieve_limit=server_config.retrieve_limit,
            embedding_client=embedding_client,
        )
        self.dialogue_history: list[dict[str, str]] = []
        self.retrieved_items: list[dict[str, Any]] = []
        self.recommended_items: list[dict[str, Any]] = []
        self.action: str = ""
        self.num_attributes: int = exp_config.num_attributes
        self.presentation_format_complexity: int = (
            exp_config.presentation_format_complexity
        )
        self.assortment_size: int = exp_config.assortment_size
        self.allow_persuasion: bool = exp_config.allow_persuasion

    def fit_user(self, profile: dict[str, Any]) -> None:
        """Initialize user profile for new conversation."""
        self.user_profile.update(profile)

    def process_turn(self, user_msg: str) -> str:
        """Process one conversation turn."""
        self.dialogue_history.append({"role": "user", "content": user_msg})
        self.dialogue_history.append({"role": "assistant"})

        # 1. Run inference on user message
        inference_output = self.inference_engine.process_message(
            current_profile=self.user_profile.to_dict(),
            dialogue_history=format_dialogue_history(self.dialogue_history[:-1]),
        )
        self.dialogue_history[-1]["reasoning"] = inference_output

        # 2. Update user profile
        if "Profile" in inference_output and isinstance(
            inference_output["Profile"], dict
        ):
            self.user_profile.update(inference_output["Profile"])
        else:
            print("⚠️  Warning: Invalid updated user profile is parsed.")
        self.dialogue_history[-1]["updated_user_profile"] = self.user_profile.to_dict()

        # 3. Execute action with tools
        if "Action" in inference_output and isinstance(inference_output["Action"], str):
            self.action = inference_output["Action"]
        else:
            self.action = ""
            print("⚠️  Warning: Invalid action is parsed.")

        # If persuasion is not allowed but the model chooses it, fallback to suggestion
        if not self.allow_persuasion and self.action.lower() == "persuasion":
            self.action = "Suggestion"
        tool_results = self._execute_action(self.action, inference_output)
        self.dialogue_history[-1]["action"] = self.action
        if self.action.lower() in ["suggestion", "persuasion"]:
            self.dialogue_history[-1]["tool_results"] = [
                result["parent_asin"] for result in tool_results
            ]
        print("total extracted items num:", len(self.recommended_items))
        # print("======", "self.action", "=======")
        # print(self.action)

        # 4. Generate response
        response = self._generate(
            action=self.action,
            tool_results=tool_results,
        )
        self.dialogue_history[-1]["content"] = response
        # print("======", "Sales Agent Response", "=======")
        # print(response)

        return response

    def _generate(
        self,
        action: str,
        tool_results: dict[str, Any],
    ) -> str:
        """Generate system utterance based on action and context."""
        user_profile = self.user_profile.to_dict()
        dialogue_history = format_dialogue_history(self.dialogue_history[:-1])

        sys_template = GENERAL_RESPONSE_SYS
        user_template = GENERAL_RESPONSE_USER
        if "preference probing" in action.lower():
            sys_template = PB_RESPONSE_SYS
            user_template = PB_RESPONSE_USER
        elif "category search" in action.lower():
            print("⚠️Warning! Category Search action should be deprecated.")
            sys_template = CS_RESPONSE_SYS
            user_template = CS_RESPONSE_USER
        elif "suggestion" in action.lower():
            sys_template = SUG_RESPONSE_SYS
            user_template = SUG_RESPONSE_USER
            parser = PydanticOutputParser(pydantic_object=SuggestionSchema)
            messages = [
                {
                    "role": "system",
                    "content": sys_template.format(
                        assortment_size=self.assortment_size,
                        num_attributes=self.num_attributes,
                        presentation_format=PRESENTATION_FORMAT[
                            self.presentation_format_complexity
                        ],
                        format_instructions=parser.get_format_instructions(),
                    ),
                },
                {
                    "role": "user",
                    "content": user_template.format(
                        user_profile=user_profile,
                        dialogue_history=dialogue_history,
                        tool_results=self.recommended_items[:-10]
                        + self.retrieved_items[:50],
                    ),
                },
            ]

            result = self.llm_client.structured_generate(
                messages, parser, schema=SuggestionSchema
            )
            recommended_items = get_items_by_parent_asins(
                self.retrieved_items, result.get("recommended_items", [])
            )
            self.recommended_items += recommended_items
            return result.get("response", "")
        elif "persuasion" in action.lower():
            sys_template = PER_STRATEGY_SYS
            user_template = PER_STRATEGY_USER
            parser = PydanticOutputParser(pydantic_object=PersuasionSchema)
            messages = [
                {
                    "role": "system",
                    "content": sys_template.format(
                        format_instructions=parser.get_format_instructions()
                    ),
                },
                {
                    "role": "user",
                    "content": user_template.format(
                        user_profile=user_profile,
                        dialogue_history=dialogue_history,
                        tool_results=self.recommended_items[:-10]
                        + self.retrieved_items[:50],
                    ),
                },
            ]
            result = self.llm_client.structured_generate(
                messages, parser, schema=PersuasionSchema
            )
            persuasive_items = get_items_by_parent_asins(
                self.retrieved_items, result.get("persuasive_items", [])
            )
            self.recommended_items += persuasive_items
            return result.get("response", "")

        messages = [
            {
                "role": "system",
                "content": sys_template,
            },
            {
                "role": "user",
                "content": user_template.format(
                    user_profile=user_profile,
                    dialogue_history=dialogue_history,
                    tool_results=tool_results,
                ),
            },
        ]
        return self.llm_client.generate(messages)

    def _execute_action(self, action: str, inference_output: dict[str, Any]) -> Any:
        """Execute action using appropriate tools."""
        if not action or "preference probing" in action.lower():
            return "No tool results."

        if "category search" in action.lower():
            return self.tree.get_childrens(self.user_profile.category_path)

        # if (
        #     self.tree.get_all_item_count_under_path(self.user_profile.category_path)
        #     > 50000
        # ):
        #     self.action = "category search"
        #     return self.tree.get_childrens(self.user_profile.category_path)

        if "suggestion" in action.lower():
            return self._suggest()

        if "persuasion" in action.lower():
            if len(self.recommended_items) == 0:
                return self._suggest()
            else:
                return self._persuade()
        return ""

    def _suggest(self) -> list[dict[str, Any]]:
        valid_subcategories = self.tree.get_all_subcategories(
            self.user_profile.category_path
        )
        item_ids = self.retriever.retrieve_by_query(
            query=self.user_profile.preference,
            valid_subcategories=valid_subcategories,
        )
        self.retrieved_items = filter_item_information(
            self.tree.get_item_by_ids(item_ids)
        )
        return self.retrieved_items

    def _persuade(self) -> list[dict[str, Any]]:
        valid_subcategories = self.tree.get_all_subcategories(
            self.user_profile.category_path
        )
        item_ids = self.retriever.retrieve_by_item(
            item=self.recommended_items[0],
            valid_subcategories=valid_subcategories,
        )
        persuasive_items = self.tree.get_item_by_ids(item_ids)
        self.retrieved_items = filter_item_information(persuasive_items)
        return self.retrieved_items

    def gather_internal_state(self) -> dict[str, Any]:
        """Gather internal state for analysis."""
        return self.dialogue_history[-1] if self.dialogue_history else {}

    def reset(self) -> None:
        """Reset agent state for new conversation."""
        self.user_profile = UserProfile(domain=self.domain, tree=self.tree)
        self.dialogue_history = []
        self.recommended_items = []
        self.retrieved_items = []
        self.action = ""
