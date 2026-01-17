"""
Configuration and constants for the Swiggy Card Sales Agent.
"""

import os
from dataclasses import dataclass
from typing import Optional

# Model configurations
LLM_MODEL = "openbmb/MiniCPM4-8B"
RETRIEVAL_MODEL = "mixedbread-ai/mxbai-edge-colbert-v0-32m"

# API configurations (can be overridden by environment variables)
LLM_API_BASE = os.getenv("LLM_API_BASE", "http://localhost:8000/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "not-needed")

# Memory store path
DEFAULT_MEMORY_PATH = os.path.join(
    os.path.dirname(__file__), "data", "user_memory.json"
)

# Token limits
MAX_CONTEXT_TOKENS = 2000
MAX_RESPONSE_TOKENS = 500

# Retrieval settings
TOP_K_RETRIEVAL = 3
RETRIEVAL_THRESHOLD = 0.5


@dataclass
class CardDetails:
    """HDFC Swiggy Credit Card details."""

    name: str = "HDFC Swiggy Credit Card"
    cashback_percent: float = 10.0
    free_delivery: bool = True
    signup_bonus: int = 500
    annual_fee: int = 500
    fee_waiver_threshold: int = 50000

    def calculate_annual_cashback(self, weekly_spend: float) -> float:
        """Calculate annual cashback based on weekly spend."""
        annual_spend = weekly_spend * 52
        return annual_spend * (self.cashback_percent / 100)

    def calculate_net_gain(self, weekly_spend: float) -> float:
        """Calculate net annual gain (cashback - fee + bonus)."""
        annual_spend = weekly_spend * 52
        cashback = self.calculate_annual_cashback(weekly_spend)

        # Fee is waived if spend exceeds threshold
        fee = 0 if annual_spend >= self.fee_waiver_threshold else self.annual_fee

        # First year includes signup bonus
        return cashback - fee + self.signup_bonus

    def is_fee_waived(self, annual_spend: float) -> bool:
        """Check if annual fee would be waived."""
        return annual_spend >= self.fee_waiver_threshold


# Global card instance
CARD = CardDetails()


@dataclass
class SessionConfig:
    """Configuration for each session type."""

    session_num: int
    name: str
    day: str
    goal: str
    max_turns: int = 10


# Session configurations
SESSION_CONFIGS = {
    1: SessionConfig(
        session_num=1,
        name="Discovery",
        day="Monday",
        goal="Learn about prospect's habits, spending patterns, and financial psychology",
        max_turns=15,
    ),
    2: SessionConfig(
        session_num=2,
        name="Pitch Adaptation",
        day="Wednesday",
        goal="Deliver personalized value pitch using stored insights",
        max_turns=10,
    ),
    3: SessionConfig(
        session_num=3,
        name="Objection Handling",
        day="Friday",
        goal="Handle objections with integrated understanding from previous sessions",
        max_turns=10,
    ),
}
