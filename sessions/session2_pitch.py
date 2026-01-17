"""
Session 2: Pitch Adaptation
Goal: Deliver personalized value pitch using stored insights
"""

from .base import BaseSessionHandler
from prompts.templates import build_pitch_prompt, build_opening_message


class Session2Pitch(BaseSessionHandler):
    """
    Session 2 handler for personalized pitch.

    Uses memory from Session 1 to deliver a tailored value proposition.
    Key: Use their numbers naturally, not "you mentioned..."
    """

    @property
    def session_num(self) -> int:
        return 2

    @property
    def session_name(self) -> str:
        return "Pitch Adaptation"

    def get_system_prompt(self) -> str:
        """Get the pitch system prompt with memory context."""
        return build_pitch_prompt(self.memory)

    def get_opening_message(self) -> str:
        """Get the personalized opening message."""
        return build_opening_message(2, self.memory)

    async def start_session(self) -> str:
        """
        Start session with personalized context check.
        """
        # Verify we have enough context for a good pitch
        if not self._has_pitch_context():
            return self._get_context_gathering_opening()

        return await super().start_session()

    def _has_pitch_context(self) -> bool:
        """Check if we have enough context for a personalized pitch."""
        return (
            self.memory.spending.weekly_spend_estimate is not None
            or self.memory.spending.orders_per_week is not None
        )

    def _get_context_gathering_opening(self) -> str:
        """Opening when we don't have enough context."""
        self._session_active = True
        opening = (
            "Hey! Good to reconnect. Before I share some numbers with you, "
            "I realized I didn't get a clear picture of your Swiggy usage last time. "
            "How often would you say you order, and roughly how much per order?"
        )
        self.conversation_history.append({"role": "assistant", "content": opening})
        return opening

    def _build_pitch_points(self) -> list:
        """Build key pitch points from memory."""
        points = []

        # Weekly/Annual savings
        if self.memory.implications.weekly_cashback_estimate:
            weekly = self.memory.implications.weekly_cashback_estimate
            annual = self.memory.implications.annual_cashback_estimate
            points.append(
                {
                    "type": "cashback",
                    "weekly": weekly,
                    "annual": annual,
                    "message": f"10% cashback = ₹{weekly:.0f}/week, ₹{annual:.0f}/year",
                }
            )

        # Fee waiver status
        if self.memory.spending.annual_spend_estimate:
            annual_spend = self.memory.spending.annual_spend_estimate
            if annual_spend >= 50000:
                points.append(
                    {
                        "type": "fee_waiver",
                        "annual_spend": annual_spend,
                        "message": f"Annual spend ₹{annual_spend:.0f} > ₹50,000 = fee waived automatically",
                    }
                )

        # Net gain
        if self.memory.implications.annual_net_gain:
            gain = self.memory.implications.annual_net_gain
            points.append(
                {
                    "type": "net_gain",
                    "value": gain,
                    "message": f"Net annual benefit: ₹{gain:.0f}",
                }
            )

        # Free delivery value (estimated)
        if self.memory.spending.orders_per_week:
            # Assume ₹30 delivery fee average
            weekly_delivery_savings = self.memory.spending.orders_per_week * 30
            annual_delivery_savings = weekly_delivery_savings * 52
            points.append(
                {
                    "type": "delivery",
                    "annual": annual_delivery_savings,
                    "message": f"Free delivery saves additional ₹{annual_delivery_savings:.0f}/year",
                }
            )

        return points

    async def process_message(self, user_message: str) -> str:
        """
        Process message with pitch-specific handling.

        Watch for:
        - Questions about specifics (answer with their numbers)
        - Early objections (acknowledge, pivot to value)
        - Interest signals (move toward next steps)
        """
        # Check if this looks like an objection
        objection_keywords = ["but", "however", "fee", "worried", "concerned"]
        if any(kw in user_message.lower() for kw in objection_keywords):
            # Handle early objection gracefully
            pass

        return await super().process_message(user_message)
