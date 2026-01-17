"""
Session 3: Objection Handling
Goal: Handle objections with integrated understanding from Sessions 1 & 2
"""

from typing import Optional
from .base import BaseSessionHandler
from prompts.templates import build_objection_prompt, build_opening_message
from memory.extractor import MemoryExtractor
from retrieval.colbert_retriever import ColBERTRetriever


class Session3Objection(BaseSessionHandler):
    """
    Session 3 handler for objection handling.

    This is where storage-time intelligence pays off:
    - No need to reason over raw conversation
    - Pre-computed numbers ready for use
    - Objections contextualized with their situation
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._retriever = ColBERTRetriever(lazy_load=True)
        self._setup_retriever()

    def _setup_retriever(self) -> None:
        """Setup the retriever with known objections."""
        if self.memory.known_objections:
            self._retriever.add_objections(self.memory.known_objections)

        # Add common objection patterns for retrieval
        common_objections = [
            {
                "text": "fee annual charge cost expensive ₹500",
                "metadata": {"type": "objection_pattern", "objection_type": "fee"},
            },
            {
                "text": "too many cards already have another card wallet",
                "metadata": {
                    "type": "objection_pattern",
                    "objection_type": "too_many_cards",
                },
            },
            {
                "text": "overspend overspending budget control spending",
                "metadata": {
                    "type": "objection_pattern",
                    "objection_type": "overspending",
                },
            },
            {
                "text": "complicated confusing complex hassle rewards",
                "metadata": {
                    "type": "objection_pattern",
                    "objection_type": "complexity",
                },
            },
        ]
        self._retriever.add_documents(common_objections)

    @property
    def session_num(self) -> int:
        return 3

    @property
    def session_name(self) -> str:
        return "Objection Handling"

    def get_system_prompt(self) -> str:
        """Get the objection handling system prompt with full context."""
        return build_objection_prompt(self.memory)

    def get_opening_message(self) -> str:
        """Get the opening for objection handling."""
        return build_opening_message(3, self.memory)

    async def process_message(self, user_message: str) -> str:
        """
        Process message with objection-specific handling.

        Steps:
        1. Identify objection type (if any)
        2. Retrieve relevant context
        3. Generate response with context
        """
        # Quick objection classification
        objection_type = self._classify_objection(user_message)

        # Get context for this objection
        context = self._get_objection_context(user_message, objection_type)

        # Generate response with enhanced context
        return await self._generate_objection_response(user_message, context)

    def _classify_objection(self, message: str) -> Optional[str]:
        """
        Quickly classify the objection type.
        This should be fast - no LLM call needed.
        """
        message_lower = message.lower()

        # Fee-related
        if any(
            word in message_lower
            for word in ["fee", "₹500", "annual", "charge", "cost", "expensive"]
        ):
            return "fee"

        # Too many cards
        if any(
            phrase in message_lower
            for phrase in ["too many", "already have", "another card", "enough cards"]
        ):
            return "too_many_cards"

        # Overspending concern
        if any(
            word in message_lower
            for word in ["overspend", "spend more", "budget", "control", "tempt"]
        ):
            return "overspending"

        # Complexity/hassle
        if any(
            word in message_lower
            for word in ["complicated", "complex", "confusing", "hassle", "bother"]
        ):
            return "complexity"

        # Not convinced
        if any(
            word in message_lower
            for word in ["not sure", "think about", "not convinced"]
        ):
            return "unconvinced"

        return None

    def _get_objection_context(
        self, message: str, objection_type: Optional[str]
    ) -> dict:
        """Get relevant context for handling the objection."""
        context = {
            "objection_type": objection_type,
            "memory_context": self.memory.to_compact_summary(),
        }

        # Add specific numbers based on objection type
        if objection_type == "fee":
            context.update(self._get_fee_context())
        elif objection_type == "too_many_cards":
            context.update(self._get_card_context())
        elif objection_type == "overspending":
            context.update(self._get_spending_context())

        # Try retrieval for additional context
        if self._retriever.index_size > 0:
            retrieved = self._retriever.retrieve(message, top_k=2)
            context["retrieved"] = [r.text for r in retrieved]

        return context

    def _get_fee_context(self) -> dict:
        """Get context for fee objection."""
        return {
            "annual_spend": self.memory.spending.annual_spend_estimate,
            "fee_waiver_threshold": 50000,
            "exceeds_threshold": self.memory.implications.exceeds_fee_waiver,
            "annual_cashback": self.memory.implications.annual_cashback_estimate,
            "net_gain": self.memory.implications.annual_net_gain,
            "signup_bonus": 500,
        }

    def _get_card_context(self) -> dict:
        """Get context for too-many-cards objection."""
        return {
            "existing_cards": len(self.memory.existing_cards),
            "card_names": [c.name for c in self.memory.existing_cards if c.name],
            "swiggy_specific_value": self.memory.implications.annual_cashback_estimate,
        }

    def _get_spending_context(self) -> dict:
        """Get context for overspending objection."""
        return {
            "current_weekly_spend": self.memory.spending.weekly_spend_estimate,
            "overspending_anxiety": self.memory.psychology.overspending_anxiety,
            "budget_conscious": self.memory.psychology.budget_conscious,
            "message": "rewards existing behavior, doesn't encourage new spending",
        }

    async def _generate_objection_response(
        self, user_message: str, context: dict
    ) -> str:
        """Generate response with objection context."""
        # Build enhanced system prompt
        system_prompt = self.get_system_prompt()

        # Add specific context to the prompt
        if context.get("objection_type"):
            system_prompt += f"\n\nCURRENT OBJECTION TYPE: {context['objection_type']}"

        if context.get("annual_spend"):
            system_prompt += (
                f"\nCustomer's annual Swiggy spend: ₹{context['annual_spend']:,.0f}"
            )

        if context.get("annual_cashback"):
            system_prompt += (
                f"\nTheir annual cashback would be: ₹{context['annual_cashback']:,.0f}"
            )

        if context.get("net_gain"):
            system_prompt += f"\nNet annual gain: ₹{context['net_gain']:,.0f}"

        # Add to conversation history
        self.conversation_history.append({"role": "user", "content": user_message})

        # Generate response
        response = await self.llm.generate(
            system_prompt=system_prompt,
            user_prompt=user_message,
            conversation_history=self.conversation_history[:-1],
            max_tokens=400,  # Keep responses concise
        )

        # Update metrics
        if self.llm.last_metrics:
            self.metrics.add_turn(
                self.llm.last_metrics.prompt_tokens,
                self.llm.last_metrics.completion_tokens,
                self.llm.last_metrics.latency_ms,
            )

        # Add response to history
        self.conversation_history.append({"role": "assistant", "content": response})

        return response

    def get_session_token_count(self) -> int:
        """Get total token count for this session (for evaluation)."""
        return self.metrics.total_tokens
