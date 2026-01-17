"""
MiniCPM-4 client for the conversational sales agent.
Supports both local inference and API-based inference.
"""

import os
import time
import json
from typing import List, Dict, Optional, Union, AsyncGenerator
from dataclasses import dataclass

try:
    import httpx

    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

try:
    from openai import AsyncOpenAI

    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


@dataclass
class GenerationMetrics:
    """Metrics from a generation call."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float


class MiniCPMClient:
    """
    Client for MiniCPM-4 model (openbmb/MiniCPM4-8B).

    Supports multiple backends:
    1. OpenAI-compatible API (vLLM, SGLang, etc.)
    2. Direct transformers inference
    3. Mock mode for testing
    """

    MODEL_NAME = "openbmb/MiniCPM4-8B"

    def __init__(
        self,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        use_local: bool = False,
        mock_mode: bool = False,
    ):
        """
        Initialize the MiniCPM client.

        Args:
            api_base: Base URL for OpenAI-compatible API
            api_key: API key (if required)
            use_local: Whether to use local transformers inference
            mock_mode: Whether to use mock responses for testing
        """
        self.api_base = api_base or os.getenv(
            "LLM_API_BASE", "http://localhost:8000/v1"
        )
        self.api_key = api_key or os.getenv("LLM_API_KEY", "not-needed")
        self.use_local = use_local
        self.mock_mode = mock_mode

        self._client = None
        self._model = None
        self._tokenizer = None
        self._last_metrics: Optional[GenerationMetrics] = None

        if not mock_mode:
            self._initialize_client()

    def _initialize_client(self) -> None:
        """Initialize the appropriate client."""
        if self.use_local:
            self._initialize_local()
        else:
            self._initialize_api_client()

    def _initialize_api_client(self) -> None:
        """Initialize OpenAI-compatible API client."""
        if HAS_OPENAI:
            self._client = AsyncOpenAI(base_url=self.api_base, api_key=self.api_key)
        elif HAS_HTTPX:
            # Fallback to httpx
            self._client = "httpx"
        else:
            print("Warning: Neither openai nor httpx installed. Using mock mode.")
            self.mock_mode = True

    def _initialize_local(self) -> None:
        """Initialize local transformers model."""
        if not HAS_TRANSFORMERS:
            print("Warning: transformers not installed. Using mock mode.")
            self.mock_mode = True
            return

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.MODEL_NAME, trust_remote_code=True
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.MODEL_NAME,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
            print(f"Loaded local model: {self.MODEL_NAME}")
        except Exception as e:
            print(f"Warning: Could not load local model: {e}")
            self.mock_mode = True

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 500,
        temperature: float = 0.7,
        conversation_history: Optional[List[Dict]] = None,
    ) -> str:
        """
        Generate a response.

        Args:
            system_prompt: The system prompt
            user_prompt: The user's message
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            conversation_history: Optional previous messages

        Returns:
            Generated response text
        """
        start_time = time.time()

        # Build messages
        messages = [{"role": "system", "content": system_prompt}]

        if conversation_history:
            messages.extend(conversation_history)

        messages.append({"role": "user", "content": user_prompt})

        if self.mock_mode:
            response = self._mock_generate(messages)
        elif self.use_local:
            response = await self._generate_local(messages, max_tokens, temperature)
        else:
            response = await self._generate_api(messages, max_tokens, temperature)

        latency_ms = (time.time() - start_time) * 1000

        # Update metrics
        self._last_metrics = GenerationMetrics(
            prompt_tokens=self._estimate_tokens(messages),
            completion_tokens=self._estimate_tokens([{"content": response}]),
            total_tokens=0,  # Will be updated
            latency_ms=latency_ms,
        )
        self._last_metrics.total_tokens = (
            self._last_metrics.prompt_tokens + self._last_metrics.completion_tokens
        )

        return response

    async def _generate_api(
        self, messages: List[Dict], max_tokens: int, temperature: float
    ) -> str:
        """Generate using OpenAI-compatible API."""
        if isinstance(self._client, str) and self._client == "httpx":
            return await self._generate_httpx(messages, max_tokens, temperature)

        try:
            response = await self._client.chat.completions.create(
                model=self.MODEL_NAME,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"API error: {e}")
            return self._mock_generate(messages)

    async def _generate_httpx(
        self, messages: List[Dict], max_tokens: int, temperature: float
    ) -> str:
        """Generate using httpx client."""
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{self.api_base}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "model": self.MODEL_NAME,
                        "messages": messages,
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                    },
                    timeout=60.0,
                )
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]
            except Exception as e:
                print(f"HTTPX error: {e}")
                return self._mock_generate(messages)

    async def _generate_local(
        self, messages: List[Dict], max_tokens: int, temperature: float
    ) -> str:
        """Generate using local transformers model."""
        try:
            # Format messages for the model
            prompt = self._format_messages_for_local(messages)

            inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)

            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    do_sample=temperature > 0,
                )

            response = self._tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )
            return response.strip()
        except Exception as e:
            print(f"Local generation error: {e}")
            return self._mock_generate(messages)

    def _format_messages_for_local(self, messages: List[Dict]) -> str:
        """Format messages for local model."""
        # MiniCPM chat format
        parts = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                parts.append(f"<|system|>\n{content}<|end|>")
            elif role == "user":
                parts.append(f"<|user|>\n{content}<|end|>")
            elif role == "assistant":
                parts.append(f"<|assistant|>\n{content}<|end|>")

        parts.append("<|assistant|>\n")
        return "\n".join(parts)

    def _mock_generate(self, messages: List[Dict]) -> str:
        """Generate mock response for testing."""
        # Get the last user message
        user_msg = ""
        for msg in reversed(messages):
            if msg["role"] == "user":
                user_msg = msg["content"].lower()
                break

        # Check for extraction request
        if "extract" in user_msg or "json" in user_msg:
            return self._mock_extraction_response(user_msg)

        # Check for objection keywords
        if any(word in user_msg for word in ["fee", "₹500", "annual"]):
            return self._mock_objection_response("fee")
        if any(word in user_msg for word in ["too many cards", "already have"]):
            return self._mock_objection_response("too_many_cards")
        if any(word in user_msg for word in ["overspend", "budget"]):
            return self._mock_objection_response("overspending")

        # Default conversational response
        return self._mock_conversation_response(messages)

    def _mock_extraction_response(self, user_msg: str) -> str:
        """Generate mock extraction JSON."""
        return json.dumps(
            {
                "profile": {
                    "location": "Bangalore",
                    "living_situation": "lives alone",
                    "work_status": "employed",
                    "profession": "software engineer",
                },
                "spending": {
                    "orders_per_week": 3.5,
                    "avg_order_value": 350,
                    "food_delivery_platform": "Swiggy",
                },
                "psychology": {
                    "budget_conscious": True,
                    "overspending_anxiety": False,
                    "reward_skepticism": False,
                    "fee_sensitivity": True,
                    "primary_concern": "wants to save money on food",
                },
                "existing_cards": [],
                "objections": [],
            },
            indent=2,
        )

    def _mock_objection_response(self, objection_type: str) -> str:
        """Generate mock objection handling response."""
        responses = {
            "fee": (
                "I understand the fee concern. With your current Swiggy spending of around "
                "₹1,500 weekly, you'll hit ₹78,000 annually - well above the ₹50,000 threshold "
                "for automatic fee waiver. Plus, your 10% cashback would be around ₹7,800/year. "
                "So you'd actually gain ₹7,800 with no fee. And there's a ₹500 signup bonus on top."
            ),
            "too_many_cards": (
                "I get that - no one wants wallet clutter. The question is: does this card "
                "replace value you're not getting elsewhere? With 10% back on Swiggy specifically, "
                "it's likely saving more on food delivery than a general rewards card. "
                "Many customers use it as their dedicated food card."
            ),
            "overspending": (
                "That's a smart concern to have. Here's the thing - this card rewards spending "
                "you're already doing, not new spending. Your current ₹1,500/week on Swiggy "
                "stays the same, you just get 10% back. Think of it as a 10% discount on "
                "something you're buying anyway."
            ),
        }
        return responses.get(objection_type, responses["fee"])

    def _mock_conversation_response(self, messages: List[Dict]) -> str:
        """Generate mock conversational response."""
        system_msg = messages[0]["content"] if messages else ""

        if "discovery" in system_msg.lower() or "session 1" in system_msg.lower():
            return (
                "Thanks for sharing that! So you're ordering from Swiggy about 3-4 times a week "
                "with orders typically around ₹300-400. That's pretty typical for busy professionals. "
                "Do you find yourself wishing you could save a bit on these orders? "
                "Any specific concerns about your current spending on food delivery?"
            )
        elif "pitch" in system_msg.lower() or "session 2" in system_msg.lower():
            return (
                "Based on your ordering pattern of about 3.5 times weekly at ₹350 average, "
                "you're spending roughly ₹1,225 weekly on Swiggy - that's about ₹63,700 annually. "
                "The Swiggy card would give you 10% cashback, which works out to around "
                "₹6,370 back in your pocket each year. The ₹500 annual fee gets waived "
                "since you'll easily cross the ₹50,000 threshold. Plus free delivery on every order "
                "and a ₹500 signup bonus. Net benefit: over ₹6,800 in the first year."
            )
        else:
            return (
                "I appreciate you raising that. Let me address it directly based on "
                "what we discussed earlier..."
            )

    def _estimate_tokens(self, messages: Union[List[Dict], str]) -> int:
        """Estimate token count (rough approximation)."""
        if isinstance(messages, str):
            return len(messages.split()) * 1.3

        total_chars = sum(len(msg.get("content", "")) for msg in messages)
        return int(total_chars / 4)  # Rough estimate: 4 chars per token

    @property
    def last_metrics(self) -> Optional[GenerationMetrics]:
        """Get metrics from the last generation call."""
        return self._last_metrics

    def get_token_usage_summary(self) -> dict:
        """Get a summary of token usage."""
        if not self._last_metrics:
            return {"error": "No generation calls yet"}

        return {
            "prompt_tokens": self._last_metrics.prompt_tokens,
            "completion_tokens": self._last_metrics.completion_tokens,
            "total_tokens": self._last_metrics.total_tokens,
            "latency_ms": round(self._last_metrics.latency_ms, 2),
        }
