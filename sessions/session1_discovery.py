"""
Session 1: Discovery
Goal: Learn about prospect's habits, spending patterns, and financial psychology
"""

from .base import BaseSessionHandler
from prompts.templates import DISCOVERY_SYSTEM_PROMPT, build_opening_message


class Session1Discovery(BaseSessionHandler):
    """
    Session 1 handler for discovery conversation.

    This is the first interaction where we learn about the prospect.
    No pitching - just understanding their situation.
    """

    @property
    def session_num(self) -> int:
        return 1

    @property
    def session_name(self) -> str:
        return "Discovery"

    def get_system_prompt(self) -> str:
        """Get the discovery system prompt."""
        return DISCOVERY_SYSTEM_PROMPT

    def get_opening_message(self) -> str:
        """Get the opening message for discovery."""
        return build_opening_message(1, self.memory)

    async def process_message(self, user_message: str) -> str:
        """
        Process message with discovery-specific handling.

        In discovery, we're focused on asking good questions
        and acknowledging what the user shares.
        """
        # Check for signals that indicate we've gathered enough
        if self._has_sufficient_discovery():
            # Wrap up discovery naturally
            pass

        return await super().process_message(user_message)

    def _has_sufficient_discovery(self) -> bool:
        """
        Check if we've gathered enough information.

        We want:
        - Food ordering frequency
        - Average spend
        - At least one psychological signal
        """
        turns = len([m for m in self.conversation_history if m["role"] == "user"])

        # Need at least 3 turns of conversation
        if turns < 3:
            return False

        # After 8 turns, wrap up regardless
        if turns >= 8:
            return True

        return False


class Session1DiscoveryGuided(Session1Discovery):
    """
    Guided version of Session 1 with specific question flow.
    Useful for ensuring we collect key information.
    """

    DISCOVERY_QUESTIONS = [
        "food ordering frequency",
        "order value",
        "platform preference",
        "living situation",
        "spending concerns",
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._questions_covered = set()

    def _identify_covered_topics(self, conversation: str) -> set:
        """Identify which discovery topics have been covered."""
        covered = set()
        conv_lower = conversation.lower()

        # Check for frequency mentions
        if any(
            word in conv_lower
            for word in ["times a week", "times per week", "daily", "often"]
        ):
            covered.add("food ordering frequency")

        # Check for value mentions
        if any(word in conv_lower for word in ["₹", "rupees", "spend", "order value"]):
            covered.add("order value")

        # Check for platform
        if any(word in conv_lower for word in ["swiggy", "zomato"]):
            covered.add("platform preference")

        # Check for living situation
        if any(
            word in conv_lower for word in ["alone", "family", "roommate", "live with"]
        ):
            covered.add("living situation")

        # Check for spending concerns
        if any(
            word in conv_lower
            for word in ["budget", "save", "expensive", "cost", "worried"]
        ):
            covered.add("spending concerns")

        return covered
