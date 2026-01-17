"""
Canonical memory schema for the conversational sales agent.
This defines the structured memory format that persists across sessions.
"""

from dataclasses import dataclass, field, asdict
from typing import List, Optional
from datetime import datetime
import json


@dataclass
class UserProfile:
    """Basic user profile information."""

    location: Optional[str] = None
    living_situation: Optional[str] = (
        None  # e.g., "lives alone", "with family", "shared apartment"
    )
    work_status: Optional[str] = (
        None  # e.g., "employed", "freelance", "founder", "student"
    )
    profession: Optional[str] = None


@dataclass
class SpendingPatterns:
    """Extracted spending patterns - the core value signals."""

    food_delivery_platform: str = "Swiggy"
    orders_per_week: Optional[float] = None
    avg_order_value: Optional[float] = None
    weekly_spend_estimate: Optional[float] = None
    annual_spend_estimate: Optional[float] = None
    other_food_spending: Optional[float] = None  # restaurants, cooking, etc.
    confidence: float = 0.0  # 0-1, how confident we are in these numbers


@dataclass
class FinancialPsychology:
    """Financial mindset and concerns - key for objection handling."""

    budget_conscious: bool = False
    overspending_anxiety: bool = False
    reward_skepticism: bool = False  # "rewards are complicated/not worth it"
    fee_sensitivity: bool = False
    credit_card_averse: bool = False
    savings_focused: bool = False
    convenience_prioritizer: bool = False

    # Extracted concerns in their own words (brief)
    primary_concern: Optional[str] = None


@dataclass
class ExistingCard:
    """Information about existing credit cards."""

    name: Optional[str] = None
    satisfaction_level: Optional[str] = None  # "satisfied", "neutral", "dissatisfied"
    usage_frequency: Optional[str] = None
    pain_points: List[str] = field(default_factory=list)


@dataclass
class CardFitSignals:
    """Pre-computed signals about card fit - used for pitch customization."""

    high_swiggy_usage: bool = False
    fee_waiver_likely: bool = False  # Will they hit ₹50k annual spend?
    net_positive_value: bool = False
    replaces_existing_need: bool = False
    matches_lifestyle: bool = False


@dataclass
class ComputedImplications:
    """Pre-computed numbers and implications - no math at inference time."""

    weekly_cashback_estimate: Optional[float] = None
    monthly_cashback_estimate: Optional[float] = None
    annual_cashback_estimate: Optional[float] = None
    annual_net_gain: Optional[float] = None  # cashback - fee + signup bonus
    months_to_offset_fee: Optional[float] = None
    exceeds_fee_waiver: bool = False


@dataclass
class Objection:
    """A known objection and how to address it."""

    objection_type: str  # "fee", "too_many_cards", "overspending", "complexity"
    brief_summary: str
    relevant_context: str  # What from their situation is relevant
    suggested_response_angle: str  # How to address using their context
    session_raised: int = 0


@dataclass
class ConversationMeta:
    """Metadata about conversations - not content."""

    sessions_completed: List[int] = field(default_factory=list)
    last_session_date: Optional[str] = None
    conversion_stage: str = (
        "discovery"  # discovery, pitched, objection_handling, converted, rejected
    )
    engagement_level: str = "neutral"  # low, neutral, high


@dataclass
class UserMemory:
    """
    The complete canonical memory for a user.

    Design principle: Store implications, not transcripts.
    Ask: "Will this help me answer an objection two days later?"
    """

    user_id: str = "default"

    # Core structured data
    profile: UserProfile = field(default_factory=UserProfile)
    spending: SpendingPatterns = field(default_factory=SpendingPatterns)
    psychology: FinancialPsychology = field(default_factory=FinancialPsychology)
    existing_cards: List[ExistingCard] = field(default_factory=list)

    # Computed insights
    fit_signals: CardFitSignals = field(default_factory=CardFitSignals)
    implications: ComputedImplications = field(default_factory=ComputedImplications)

    # Objections (for vector retrieval)
    known_objections: List[Objection] = field(default_factory=list)

    # Meta
    meta: ConversationMeta = field(default_factory=ConversationMeta)

    # Timestamps
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON storage."""
        return asdict(self)

    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "UserMemory":
        """Create from dictionary."""
        memory = cls()

        if "user_id" in data:
            memory.user_id = data["user_id"]

        if "profile" in data:
            memory.profile = UserProfile(**data["profile"])

        if "spending" in data:
            memory.spending = SpendingPatterns(**data["spending"])

        if "psychology" in data:
            memory.psychology = FinancialPsychology(**data["psychology"])

        if "existing_cards" in data:
            memory.existing_cards = [
                ExistingCard(**card) for card in data["existing_cards"]
            ]

        if "fit_signals" in data:
            memory.fit_signals = CardFitSignals(**data["fit_signals"])

        if "implications" in data:
            memory.implications = ComputedImplications(**data["implications"])

        if "known_objections" in data:
            memory.known_objections = [
                Objection(**obj) for obj in data["known_objections"]
            ]

        if "meta" in data:
            memory.meta = ConversationMeta(**data["meta"])

        if "created_at" in data:
            memory.created_at = data["created_at"]
        if "updated_at" in data:
            memory.updated_at = data["updated_at"]

        return memory

    @classmethod
    def from_json(cls, json_str: str) -> "UserMemory":
        """Create from JSON string."""
        return cls.from_dict(json.loads(json_str))

    def compute_implications(self) -> None:
        """
        Compute implications from spending patterns.
        This is where storage-time intelligence happens.
        """
        from config import CARD

        # Calculate weekly spend if we have the components
        if self.spending.orders_per_week and self.spending.avg_order_value:
            self.spending.weekly_spend_estimate = (
                self.spending.orders_per_week * self.spending.avg_order_value
            )
            self.spending.annual_spend_estimate = (
                self.spending.weekly_spend_estimate * 52
            )
            self.spending.confidence = 0.8

        # Compute cashback implications
        if self.spending.weekly_spend_estimate:
            weekly_spend = self.spending.weekly_spend_estimate
            annual_spend = self.spending.annual_spend_estimate or weekly_spend * 52

            self.implications.weekly_cashback_estimate = weekly_spend * (
                CARD.cashback_percent / 100
            )
            self.implications.monthly_cashback_estimate = (
                self.implications.weekly_cashback_estimate * 4.33
            )
            self.implications.annual_cashback_estimate = CARD.calculate_annual_cashback(
                weekly_spend
            )
            self.implications.annual_net_gain = CARD.calculate_net_gain(weekly_spend)
            self.implications.exceeds_fee_waiver = CARD.is_fee_waived(annual_spend)

            if self.implications.weekly_cashback_estimate > 0:
                self.implications.months_to_offset_fee = CARD.annual_fee / (
                    self.implications.monthly_cashback_estimate or 1
                )

        # Compute fit signals
        if self.spending.orders_per_week:
            self.fit_signals.high_swiggy_usage = self.spending.orders_per_week >= 3

        if self.spending.annual_spend_estimate:
            self.fit_signals.fee_waiver_likely = (
                self.spending.annual_spend_estimate >= CARD.fee_waiver_threshold
            )

        if self.implications.annual_net_gain:
            self.fit_signals.net_positive_value = self.implications.annual_net_gain > 0

    def get_pitch_context(self) -> dict:
        """Get relevant context for Session 2 pitch."""
        return {
            "weekly_spend": self.spending.weekly_spend_estimate,
            "annual_spend": self.spending.annual_spend_estimate,
            "weekly_cashback": self.implications.weekly_cashback_estimate,
            "annual_cashback": self.implications.annual_cashback_estimate,
            "net_gain": self.implications.annual_net_gain,
            "fee_waived": self.implications.exceeds_fee_waiver,
            "budget_conscious": self.psychology.budget_conscious,
            "orders_per_week": self.spending.orders_per_week,
            "work_status": self.profile.work_status,
            "living_situation": self.profile.living_situation,
        }

    def get_objection_context(self, objection_type: str) -> dict:
        """Get relevant context for handling a specific objection."""
        context = self.get_pitch_context()

        # Add objection-specific context
        if objection_type == "fee":
            context["months_to_offset"] = self.implications.months_to_offset_fee
            context["exceeds_waiver"] = self.implications.exceeds_fee_waiver

        elif objection_type == "too_many_cards":
            context["existing_cards"] = len(self.existing_cards)
            context["card_pain_points"] = [
                card.pain_points for card in self.existing_cards if card.pain_points
            ]

        elif objection_type == "overspending":
            context["overspending_anxiety"] = self.psychology.overspending_anxiety
            context["savings_focused"] = self.psychology.savings_focused

        return context

    def to_compact_summary(self) -> str:
        """
        Generate a compact text summary for LLM context.
        This is what gets injected into prompts - must be token-efficient.
        """
        parts = []

        # Profile (brief)
        if self.profile.work_status or self.profile.living_situation:
            profile_str = f"Profile: {self.profile.work_status or 'unknown work'}"
            if self.profile.living_situation:
                profile_str += f", {self.profile.living_situation}"
            parts.append(profile_str)

        # Spending (key numbers)
        if self.spending.weekly_spend_estimate:
            parts.append(
                f"Swiggy: ~{self.spending.orders_per_week:.1f}x/week, "
                f"₹{self.spending.avg_order_value:.0f}/order, "
                f"₹{self.spending.weekly_spend_estimate:.0f}/week"
            )

        # Pre-computed value (the key pitch numbers)
        if self.implications.annual_cashback_estimate:
            value_str = f"Value: ₹{self.implications.annual_cashback_estimate:.0f}/year cashback"
            if self.implications.exceeds_fee_waiver:
                value_str += ", fee waived"
            if self.implications.annual_net_gain:
                value_str += f", net gain ₹{self.implications.annual_net_gain:.0f}"
            parts.append(value_str)

        # Psychology (brief flags)
        psych_flags = []
        if self.psychology.budget_conscious:
            psych_flags.append("budget-conscious")
        if self.psychology.overspending_anxiety:
            psych_flags.append("overspending-worry")
        if self.psychology.fee_sensitivity:
            psych_flags.append("fee-sensitive")
        if self.psychology.reward_skepticism:
            psych_flags.append("reward-skeptic")

        if psych_flags:
            parts.append(f"Mindset: {', '.join(psych_flags)}")

        return " | ".join(parts)
