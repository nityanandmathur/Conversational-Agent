"""
LLM-based memory extraction from conversations.
This is where storage-time intelligence happens.
"""

import json
import re
from typing import Optional, Tuple, List

from .schema import (
    UserMemory,
    SpendingPatterns,
    FinancialPsychology,
    Objection,
    ExistingCard,
)


class MemoryExtractor:
    """
    Extracts structured memory from conversation using LLM.

    Design principle: Extract implications, not transcripts.
    """

    def __init__(self, llm_client):
        """
        Initialize the extractor.

        Args:
            llm_client: The LLM client for extraction calls
        """
        self.llm = llm_client

    async def extract_from_conversation(
        self, conversation: List[dict], existing_memory: UserMemory, session_num: int
    ) -> UserMemory:
        """
        Extract structured memory from a conversation.

        Args:
            conversation: List of {"role": str, "content": str} messages
            existing_memory: The current memory state
            session_num: Which session this is

        Returns:
            Updated UserMemory with extracted information
        """
        # Build extraction prompt
        extraction_prompt = self._build_extraction_prompt(conversation, session_num)

        # Call LLM for extraction
        response = await self.llm.generate(
            system_prompt=EXTRACTION_SYSTEM_PROMPT,
            user_prompt=extraction_prompt,
            max_tokens=1000,
        )

        # Parse the extraction response
        extracted = self._parse_extraction_response(response)

        # Merge into existing memory
        updated_memory = self._merge_extraction(existing_memory, extracted, session_num)

        return updated_memory

    def _build_extraction_prompt(
        self, conversation: List[dict], session_num: int
    ) -> str:
        """Build the prompt for extraction."""
        # Convert conversation to readable format
        conv_text = "\n".join(
            [
                f"{'Customer' if msg['role'] == 'user' else 'Agent'}: {msg['content']}"
                for msg in conversation
            ]
        )

        return f"""Session {session_num} Conversation:

{conv_text}

Extract the following information in JSON format. Only include fields where you have clear evidence from the conversation. Use null for unknown values.

{{
    "profile": {{
        "location": "city or area if mentioned",
        "living_situation": "alone/family/roommates if mentioned", 
        "work_status": "employed/freelance/founder/student if mentioned",
        "profession": "specific job if mentioned"
    }},
    "spending": {{
        "orders_per_week": number or null,
        "avg_order_value": number or null,
        "food_delivery_platform": "Swiggy/Zomato/both"
    }},
    "psychology": {{
        "budget_conscious": true/false,
        "overspending_anxiety": true/false,
        "reward_skepticism": true/false,
        "fee_sensitivity": true/false,
        "credit_card_averse": true/false,
        "savings_focused": true/false,
        "convenience_prioritizer": true/false,
        "primary_concern": "brief summary of main concern if any"
    }},
    "existing_cards": [
        {{"name": "card name", "satisfaction_level": "satisfied/neutral/dissatisfied"}}
    ],
    "objections": [
        {{
            "objection_type": "fee/too_many_cards/overspending/complexity/other",
            "brief_summary": "what they said",
            "relevant_context": "what from their situation makes this objection make sense"
        }}
    ]
}}

Important:
- Extract NUMBERS explicitly (e.g., "3-4 times" = 3.5, "₹300-400" = 350)
- Identify PSYCHOLOGICAL signals from how they talk, not just what they say
- Note any OBJECTIONS or concerns raised
- Be CONSERVATIVE - only extract what's clearly stated or strongly implied"""

    def _parse_extraction_response(self, response: str) -> dict:
        """Parse the LLM extraction response."""
        # Try to extract JSON from the response
        try:
            # Look for JSON block
            json_match = re.search(r"\{[\s\S]*\}", response)
            if json_match:
                return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass

        # Return empty dict if parsing fails
        return {}

    def _merge_extraction(
        self, memory: UserMemory, extracted: dict, session_num: int
    ) -> UserMemory:
        """Merge extracted data into existing memory."""

        # Update profile
        if "profile" in extracted:
            prof = extracted["profile"]
            if prof.get("location"):
                memory.profile.location = prof["location"]
            if prof.get("living_situation"):
                memory.profile.living_situation = prof["living_situation"]
            if prof.get("work_status"):
                memory.profile.work_status = prof["work_status"]
            if prof.get("profession"):
                memory.profile.profession = prof["profession"]

        # Update spending
        if "spending" in extracted:
            spend = extracted["spending"]
            if spend.get("orders_per_week") is not None:
                memory.spending.orders_per_week = float(spend["orders_per_week"])
            if spend.get("avg_order_value") is not None:
                memory.spending.avg_order_value = float(spend["avg_order_value"])
            if spend.get("food_delivery_platform"):
                memory.spending.food_delivery_platform = spend["food_delivery_platform"]

        # Update psychology
        if "psychology" in extracted:
            psych = extracted["psychology"]
            if psych.get("budget_conscious"):
                memory.psychology.budget_conscious = psych["budget_conscious"]
            if psych.get("overspending_anxiety"):
                memory.psychology.overspending_anxiety = psych["overspending_anxiety"]
            if psych.get("reward_skepticism"):
                memory.psychology.reward_skepticism = psych["reward_skepticism"]
            if psych.get("fee_sensitivity"):
                memory.psychology.fee_sensitivity = psych["fee_sensitivity"]
            if psych.get("credit_card_averse"):
                memory.psychology.credit_card_averse = psych["credit_card_averse"]
            if psych.get("savings_focused"):
                memory.psychology.savings_focused = psych["savings_focused"]
            if psych.get("convenience_prioritizer"):
                memory.psychology.convenience_prioritizer = psych[
                    "convenience_prioritizer"
                ]
            if psych.get("primary_concern"):
                memory.psychology.primary_concern = psych["primary_concern"]

        # Update existing cards
        if "existing_cards" in extracted and extracted["existing_cards"]:
            for card_data in extracted["existing_cards"]:
                card = ExistingCard(
                    name=card_data.get("name"),
                    satisfaction_level=card_data.get("satisfaction_level"),
                )
                memory.existing_cards.append(card)

        # Update objections
        if "objections" in extracted and extracted["objections"]:
            for obj_data in extracted["objections"]:
                objection = Objection(
                    objection_type=obj_data.get("objection_type", "other"),
                    brief_summary=obj_data.get("brief_summary", ""),
                    relevant_context=obj_data.get("relevant_context", ""),
                    suggested_response_angle="",  # Will be computed later
                    session_raised=session_num,
                )
                memory.known_objections.append(objection)

        # Recompute implications
        memory.compute_implications()

        return memory

    def extract_objection_type(self, user_message: str) -> Optional[str]:
        """
        Quick extraction of objection type from a user message.
        Used in Session 3 for fast objection routing.
        """
        message_lower = user_message.lower()

        # Fee-related
        if any(
            word in message_lower
            for word in ["fee", "₹500", "annual", "charge", "cost"]
        ):
            return "fee"

        # Too many cards
        if any(
            phrase in message_lower
            for phrase in ["too many cards", "already have", "another card"]
        ):
            return "too_many_cards"

        # Overspending
        if any(
            word in message_lower
            for word in ["overspend", "spend more", "budget", "control"]
        ):
            return "overspending"

        # Complexity
        if any(
            word in message_lower
            for word in ["complicated", "complex", "confusing", "hassle"]
        ):
            return "complexity"

        return None


# System prompt for extraction
EXTRACTION_SYSTEM_PROMPT = """You are an expert at extracting structured information from sales conversations.

Your task is to identify:
1. FACTUAL information (numbers, locations, job status)
2. PSYCHOLOGICAL signals (budget concerns, anxieties, preferences)
3. OBJECTIONS or hesitations

Rules:
- Be conservative - only extract what's clearly stated or strongly implied
- Convert ranges to midpoint numbers (e.g., "3-4 times" = 3.5)
- Note psychological signals from HOW they say things, not just what
- An objection is any concern, hesitation, or pushback

Output ONLY valid JSON."""
