from abc import ABC, abstractmethod


class UserAgent(ABC):
    """
    Abstract base class for a simulated user agent for interacting with the sales agent.
    Maintains user state, preferences, and purchase status.
    """

    def __init__(self):
        self.dialogue_history = []
        self.profile = {}
        self.purchased = False
        self.end_conversation = False

    @abstractmethod
    def fit(self, profile):
        """Fit the user agent with the given user profile."""
        pass

    @abstractmethod
    def get_initial_message(self):
        """Return the initial message from the user to start the conversation."""
        pass

    @abstractmethod
    def process_turn(self, sales_msg):
        """
        Process the sales agent's message and return the user's response.
        Update internal state.
        """
        pass

    @abstractmethod
    def get_status(self):
        """Return the current status of the user agent.

        This status is used by callers to decide whether the simulated user
        has completed a purchase or intends to end the conversation.

        Returns:
            dict: A mapping with the following boolean keys:
                - 'purchased': True if the user has completed a purchase.
                - 'end_conversation': True if the user intends to end the conversation.
        """
        pass

    @abstractmethod
    def reset(self):
        """Reset the user agent's state for a new conversation."""
        pass
