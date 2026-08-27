import argparse
from dataclasses import dataclass, field

# Constant configuration values (determined at import time)
QDRANT_SERVER = "<your-server>:6333/"
QDRANT_TIMEOUT = 600


# The hosted model name also selects the provider: gemini-*/gemma-* are served by Google,
# anything else by OpenAI (see src/tool/api_calls.py:provider_for_model).
PRICED_CHAT_MODEL = "gemini-3-flash-preview"
# PRICED_CHAT_MODEL = "gemini-2.5-flash-lite"


@dataclass
class ModelConfig:
    """Model configuration"""

    emb_model_name: str = "Qwen/Qwen3-Embedding-0.6B"
    local_chat_model: str = "openai/gpt-oss-20b"
    priced_chat_model: str = PRICED_CHAT_MODEL


@dataclass
class ServerConfig:
    """Main server configuration (runtime only)"""

    model: ModelConfig = field(default_factory=ModelConfig)
    emb_api_base_url: str = "<your-server>:8000"
    chat_api_base_url: str = "<your-server>:8001"
    retrieve_limit: int = 50
    max_workers: int = 20  # Maximum number of parallel conversations
    sales_agent_use_host: bool = False  # Whether sales agent uses hosted API
    user_agent_use_host: bool = False  # Whether user agent uses hosted API
    use_decision_module: bool = False  # Whether to attach decision module to user agent
    ablation_mode: str = "none"  # "none", "no_item_selector", or "no_hesitation"

    @classmethod
    def from_args(cls, args):
        """Create config from command line arguments"""
        return cls(
            model=ModelConfig(
                emb_model_name=args.emb_model_name,
                local_chat_model=args.local_chat_model,
                priced_chat_model=args.priced_chat_model,
            ),
            emb_api_base_url=args.emb_api_base_url,
            chat_api_base_url=args.chat_api_base_url,
            retrieve_limit=args.retrieve_limit,
            max_workers=args.max_workers,
            sales_agent_use_host=args.sales_agent_use_host,
            user_agent_use_host=args.user_agent_use_host,
            use_decision_module=args.use_decision_module,
            ablation_mode=args.ablation_mode,
        )

    @staticmethod
    def add_args_to_parser(parser: argparse.ArgumentParser):
        """Add configuration arguments to an existing parser"""
        model_group = parser.add_argument_group("Model Configuration")
        model_group.add_argument(
            "--emb-model-name",
            type=str,
            default="Qwen/Qwen3-Embedding-0.6B",
            help="Embedding model name",
        )
        model_group.add_argument(
            "--local-chat-model",
            type=str,
            default="openai/gpt-oss-20b",
            help="Local chat model name",
        )
        model_group.add_argument(
            "--priced-chat-model",
            type=str,
            default=PRICED_CHAT_MODEL,
            help="Priced chat model name",
        )
        model_group.add_argument(
            "--emb-api-base-url",
            type=str,
            default="<your-server>:8000",
            help="Embedding API base URL",
        )
        model_group.add_argument(
            "--chat-api-base-url",
            type=str,
            default="<your-server>:8001",
            help="Chat API base URL",
        )
        model_group.add_argument(
            "--retrieve-limit",
            type=int,
            default=50,
            help="Maximum items to retrieve",
        )
        model_group.add_argument(
            "--max-workers",
            type=int,
            default=20,
            help="Maximum number of parallel conversations",
        )
        model_group.add_argument(
            "--sales-agent-use-host",
            dest="sales_agent_use_host",
            action="store_true",
            help="Use hosted API for sales agent instead of local server (default: use local)",
        )
        model_group.add_argument(
            "--user-agent-use-host",
            dest="user_agent_use_host",
            action="store_true",
            help="Use hosted API for user agent instead of local server (default: use local)",
        )
        model_group.add_argument(
            "--use-decision-module",
            dest="use_decision_module",
            action="store_true",
            help="Attach decision module to user agent for hesitation-aware decision making",
        )


@dataclass
class ExperimentConfig:
    """Experiment configuration"""

    domain: str = "Electronics"
    max_turns: int = 20
    num_users: int = 50
    save_path: str = "results/tmp.json"
    synthesize_persona: bool = False
    user_agent: str = "hesitator"
    dialogue_openness: str = "Neutral"
    pickiness: int = 2
    assortment_size: int = 5
    num_attributes: int = 5
    presentation_format_complexity: int = 1
    preference_uncertainty: int = 1
    time_pressure: int = 1
    human_mode: str = "none"  # "none", "sales", or "user"
    custom_profile: bool = False  # Whether to create custom user profile
    ablation_mode: str = "none"  # "none", "no_item_selector", or "no_hesitation"
    allow_persuasion: bool = (
        False  # Whether the sales agent can choose the Persuasion action
    )

    @classmethod
    def from_args(cls, args):
        """Create config from command line arguments"""
        return cls(
            domain=args.domain,
            max_turns=args.max_turns,
            num_users=args.num_users,
            save_path=args.save_path,
            synthesize_persona=args.synthesize_persona,
            user_agent=args.user_agent,
            dialogue_openness=args.dialogue_openness,
            pickiness=args.pickiness,
            assortment_size=args.assortment_size,
            num_attributes=args.num_attributes,
            presentation_format_complexity=args.presentation_format_complexity,
            preference_uncertainty=args.preference_uncertainty,
            time_pressure=args.time_pressure,
            human_mode=args.human_mode,
            custom_profile=args.custom_profile,
            ablation_mode=args.ablation_mode,
            allow_persuasion=args.allow_persuasion,
        )

    @staticmethod
    def add_args_to_parser(parser: argparse.ArgumentParser):
        """Add experiment arguments to an existing parser"""
        exp_group = parser.add_argument_group("Experiment Configuration")
        exp_group.add_argument(
            "--domain",
            type=str,
            default="Electronics",
            help="Product domain (e.g., Electronics)",
        )
        exp_group.add_argument(
            "--max-turns",
            type=int,
            default=20,
            help="Maximum number of conversation turns",
        )
        exp_group.add_argument(
            "--num-users",
            type=int,
            default=50,
            help="Number of user profiles to test",
        )
        exp_group.add_argument(
            "--save-path",
            type=str,
            default="results/tmp.json",
            help="Path to save the results",
        )
        exp_group.add_argument(
            "--synthesize-persona",
            action="store_true",
            help="Whether to synthesize user personas",
        )
        exp_group.add_argument(
            "--user-agent",
            type=str,
            default="hesitator",
            choices=["hesitator", "recusersim", "personalens", "usersimcrs"],
            help="Type of user agent behavior",
        )
        exp_group.add_argument(
            "--dialogue-openness",
            type=str,
            default="Neutral",
            choices=["Active", "Neutral", "Passive"],
            help="User's dialogue openness level.",
        )
        exp_group.add_argument(
            "--pickiness",
            type=int,
            default=2,
            choices=range(1, 4),
            help="User's pickiness level (1-3)",
        )
        exp_group.add_argument(
            "--assortment-size",
            type=int,
            default=5,
            help="Number of items to recommend in each suggestion",
        )
        exp_group.add_argument(
            "--num-attributes",
            type=int,
            default=5,
            help="Number of key attributes to present for each recommended item",
        )
        exp_group.add_argument(
            "--presentation-format-complexity",
            type=int,
            default=1,
            choices=[1, 3],
            help="Complexity level of presentation format for recommended items (1: Organized, 3: Random)",
        )
        exp_group.add_argument(
            "--preference-uncertainty",
            type=int,
            default=1,
            choices=range(1, 4),
            help="User's preference uncertainty level (1-3)",
        )
        exp_group.add_argument(
            "--time-pressure",
            type=int,
            default=1,
            choices=range(1, 4),
            help="User's time pressure level (1-3)",
        )
        exp_group.add_argument(
            "--human-mode",
            type=str,
            default="none",
            choices=["none", "sales", "user"],
            help="Human interaction mode: 'none' for AI-only, 'sales' to play as sales agent, 'user' to play as user",
        )
        exp_group.add_argument(
            "--custom-profile",
            action="store_true",
            help="Create a custom user profile by inputting current needs and budget interactively",
        )
        exp_group.add_argument(
            "--ablation-mode",
            type=str,
            default="none",
            choices=["none", "no_item_selector", "no_hesitation"],
            help="Ablation mode: 'none' for full model, 'no_item_selector' to replace item selector with basic rating, 'no_hesitation' to skip hesitation module",
        )
        exp_group.add_argument(
            "--allow-persuasion",
            dest="allow_persuasion",
            action="store_true",
            help="Allow the sales agent to choose the Persuasion action (default: disabled, falls back to Suggestion)",
        )
