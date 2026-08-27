"""Human agent wrappers for interactive conversations."""

from typing import Any

from src.user_agent.base_user_agent import UserAgent


def create_custom_user_profile(domain: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create a custom user profile by asking for user input.

    Returns:
        tuple: (user_profile_for_user, user_profile_for_sales)
    """
    print("\n" + "=" * 60)
    print("CREATE YOUR CUSTOM USER PROFILE")
    print("=" * 60)

    # Get current needs
    print("\n📋 What are your current needs/requirements?")
    print("(Describe what you're looking for. Press Enter twice to finish)")
    lines = []
    empty_count = 0
    while empty_count < 1:
        line = input()
        if line == "":
            empty_count += 1
        else:
            empty_count = 0
            lines.append(line)
    current_needs = "\n".join(lines).strip()

    # Get budget
    print("\n💰 What is your budget?")
    print("(You can enter a range like '100-200' or a single amount like '150')")
    budget_input = input().strip()

    # Parse budget
    if "-" in budget_input:
        try:
            parts = budget_input.split("-")
            min_budget = float(parts[0].strip())
            max_budget = float(parts[1].strip())
            budget_range = [min_budget, max_budget]
            budget_str = f"${min_budget}-${max_budget}"
        except Exception:
            budget_range = [0.0, 1000.0]
            budget_str = budget_input
    else:
        try:
            amount = float(budget_input)
            budget_range = [amount * 0.8, amount * 1.2]  # ±20%
            budget_str = f"around ${amount}"
        except Exception:
            budget_range = [0.0, 1000.0]
            budget_str = budget_input

    # Optional: personality
    print("\n🎭 What's your shopping personality? (optional, press Enter to skip)")
    print("(e.g., 'patient and detail-oriented', 'quick decision maker', etc.)")
    personality = input().strip()
    if not personality:
        personality = "neutral shopper"

    print("\n" + "=" * 60)
    print("✅ Custom profile created!")
    print("=" * 60)

    # Profile for the user agent (full details)
    user_profile_for_user = {
        "Current Needs": current_needs,
        "Budget": budget_str,
        "Expected Price Range": budget_range,
        "Personality": personality,
        "Domain": domain,
    }

    # Profile for the sales agent (what they can infer)
    user_profile_for_sales = {
        "Preference": current_needs,
        "Expected Price Range": budget_range,
        "Category Path": [domain],
        "Personality": {"Shopping Style": personality},
    }

    return user_profile_for_user, user_profile_for_sales


class HumanSalesAgent:
    """Human-controlled sales agent wrapper."""

    def __init__(self, domain: str, **kwargs):
        self.domain = domain
        self.dialogue_history = []
        self.user_profile = {}

    def fit_user(self, profile: dict[str, Any]) -> None:
        """Initialize user profile for new conversation."""
        self.user_profile = profile
        print("\n" + "=" * 60)
        print("USER PROFILE INFORMATION (visible to sales agent)")
        print("=" * 60)
        print(f"Domain: {self.domain}")
        for key, value in profile.items():
            print(f"{key}: {value}")
        print("=" * 60 + "\n")

    def process_turn(self, user_msg: str) -> str:
        """Process one conversation turn with human input."""
        self.dialogue_history.append({"role": "user", "content": user_msg})

        print("\n" + "=" * 60)
        print("USER MESSAGE")
        print("=" * 60)
        print(user_msg)
        print("=" * 60)

        # Get human input
        print("\nSales Agent (you), please enter your response:")
        print("(Press Enter twice to finish)")
        lines = []
        empty_count = 0
        while empty_count < 1:
            line = input()
            if line == "":
                empty_count += 1
            else:
                empty_count = 0
                lines.append(line)

        response = "\n".join(lines).strip()
        self.dialogue_history.append({"role": "assistant", "content": response})
        return response

    def gather_internal_state(self) -> dict[str, Any]:
        """Gather internal state for analysis."""
        return {
            "content": self.dialogue_history[-1]["content"]
            if self.dialogue_history
            else "",
            "role": "human_sales_agent",
        }

    def reset(self) -> None:
        """Reset agent state for new conversation."""
        self.dialogue_history = []
        self.user_profile = {}


class HumanUserAgent(UserAgent):
    """Human-controlled user agent wrapper."""

    def __init__(self, **kwargs):
        super().__init__()
        self.profile = {}
        self.dialogue_history = []
        self.purchased = False
        self.end_conversation = False

    def fit(self, profile: dict[str, Any]) -> None:
        """Fit the user agent with the given user profile."""
        self.profile = profile
        print("\n" + "=" * 60)
        print("YOUR USER PROFILE")
        print("=" * 60)
        for key, value in profile.items():
            print(f"{key}: {value}")
        print("=" * 60 + "\n")

    def get_initial_message(self) -> str:
        """Return the initial message from the user to start the conversation."""
        print("\n" + "=" * 60)
        print("CONVERSATION START")
        print("=" * 60)
        print("User (you), please enter your initial message to the sales agent:")
        print("(Press Enter twice to finish)")
        lines = []
        empty_count = 0
        while empty_count < 1:
            line = input()
            if line == "":
                empty_count += 1
            else:
                empty_count = 0
                lines.append(line)

        initial_msg = "\n".join(lines).strip()
        self.dialogue_history.append({"role": "user", "content": initial_msg})
        return initial_msg

    def process_turn(self, sales_msg: str) -> str:
        """Process the sales agent's message and return the user's response."""
        self.dialogue_history.append({"role": "assistant", "content": sales_msg})

        print("\n" + "=" * 60)
        print("SALES AGENT MESSAGE")
        print("=" * 60)
        print(sales_msg)
        print("=" * 60)

        # Ask for user response
        print("\nUser (you), please enter your response:")
        print("(Press Enter twice to finish)")
        lines = []
        empty_count = 0
        while empty_count < 1:
            line = input()
            if line == "":
                empty_count += 1
            else:
                empty_count = 0
                lines.append(line)

        response = "\n".join(lines).strip()
        self.dialogue_history.append({"role": "user", "content": response})

        # Ask about status
        print("\nDid you make a purchase? (yes/no): ", end="")
        purchase_input = input().strip().lower()
        if purchase_input in ["yes", "y"]:
            self.purchased = True
            self.end_conversation = True

        if not self.end_conversation:
            print("Do you want to end the conversation? (yes/no): ", end="")
            end_input = input().strip().lower()
            if end_input in ["yes", "y"]:
                self.end_conversation = True

        return response

    def get_status(self) -> dict[str, bool]:
        """Return the current status of the user agent."""
        return {
            "purchased": self.purchased,
            "end_conversation": self.end_conversation,
        }

    def gather_internal_state(self) -> dict[str, Any]:
        """Gather internal state for analysis."""
        return {
            "content": self.dialogue_history[-1]["content"]
            if self.dialogue_history
            else "",
            "role": "human_user_agent",
            "purchased": self.purchased,
            "end_conversation": self.end_conversation,
        }

    def reset(self) -> None:
        """Reset the user agent's state for a new conversation."""
        self.dialogue_history = []
        self.profile = {}
        self.purchased = False
        self.end_conversation = False
