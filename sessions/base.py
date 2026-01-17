"""
Base session handler with common functionality.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import time

from memory.schema import UserMemory
from memory.store import MemoryStore
from llm.minicpm_client import MiniCPMClient


@dataclass
class SessionMetrics:
    """Metrics collected during a session."""

    session_num: int
    turns: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_latency_ms: float = 0.0
    extraction_tokens: int = 0

    def add_turn(self, prompt_tokens: int, completion_tokens: int, latency_ms: float):
        """Add metrics from a turn."""
        self.turns += 1
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.total_latency_ms += latency_ms

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.turns if self.turns > 0 else 0

    def to_dict(self) -> dict:
        return {
            "session": self.session_num,
            "turns": self.turns,
            "total_tokens": self.total_tokens,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "extraction_tokens": self.extraction_tokens,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
        }


class BaseSessionHandler(ABC):
    """
    Base class for session handlers.

    Each session type (Discovery, Pitch, Objection) extends this.
    """

    def __init__(
        self, llm_client: MiniCPMClient, memory_store: MemoryStore, memory: UserMemory
    ):
        """
        Initialize the session handler.

        Args:
            llm_client: The LLM client for generation
            memory_store: The memory store for persistence
            memory: The current user memory
        """
        self.llm = llm_client
        self.memory_store = memory_store
        self.memory = memory

        self.conversation_history: List[Dict[str, str]] = []
        self.metrics = SessionMetrics(session_num=self.session_num)
        self._session_active = False

    @property
    @abstractmethod
    def session_num(self) -> int:
        """The session number (1, 2, or 3)."""
        pass

    @property
    @abstractmethod
    def session_name(self) -> str:
        """The session name."""
        pass

    @abstractmethod
    def get_system_prompt(self) -> str:
        """Get the system prompt for this session."""
        pass

    @abstractmethod
    def get_opening_message(self) -> str:
        """Get the opening message for this session."""
        pass

    async def start_session(self) -> str:
        """
        Start the session and return the opening message.

        Returns:
            The agent's opening message
        """
        self._session_active = True
        opening = self.get_opening_message()

        # Add to conversation history
        self.conversation_history.append({"role": "assistant", "content": opening})

        return opening

    async def process_message(self, user_message: str) -> str:
        """
        Process a user message and generate a response.

        Args:
            user_message: The user's message

        Returns:
            The agent's response
        """
        if not self._session_active:
            await self.start_session()

        # Add user message to history
        self.conversation_history.append({"role": "user", "content": user_message})

        # Generate response
        start_time = time.time()

        response = await self.llm.generate(
            system_prompt=self.get_system_prompt(),
            user_prompt=user_message,
            conversation_history=self.conversation_history[
                :-1
            ],  # Exclude current message (already in prompt)
        )

        latency_ms = (time.time() - start_time) * 1000

        # Update metrics
        if self.llm.last_metrics:
            self.metrics.add_turn(
                self.llm.last_metrics.prompt_tokens,
                self.llm.last_metrics.completion_tokens,
                latency_ms,
            )

        # Add response to history
        self.conversation_history.append({"role": "assistant", "content": response})

        return response

    async def end_session(self) -> Tuple[UserMemory, SessionMetrics]:
        """
        End the session, extract memory, and return results.

        Returns:
            Tuple of (updated memory, session metrics)
        """
        self._session_active = False

        # Extract and update memory
        await self._extract_and_update_memory()

        # Update session tracking
        self.memory_store.update_session(self.memory, self.session_num)

        return self.memory, self.metrics

    async def _extract_and_update_memory(self) -> None:
        """Extract information from conversation and update memory."""
        from memory.extractor import MemoryExtractor

        extractor = MemoryExtractor(self.llm)

        # Only extract if there was actual conversation
        if len(self.conversation_history) > 1:
            start_time = time.time()

            self.memory = await extractor.extract_from_conversation(
                self.conversation_history, self.memory, self.session_num
            )

            # Track extraction token usage
            if self.llm.last_metrics:
                self.metrics.extraction_tokens = self.llm.last_metrics.total_tokens

    def get_conversation_summary(self) -> str:
        """Get a readable summary of the conversation."""
        lines = []
        for msg in self.conversation_history:
            role = "Agent" if msg["role"] == "assistant" else "Customer"
            lines.append(f"{role}: {msg['content']}")
        return "\n\n".join(lines)

    def is_exit_message(self, message: str) -> bool:
        """Check if message indicates user wants to end session."""
        exit_phrases = [
            "bye",
            "goodbye",
            "talk later",
            "gotta go",
            "have to go",
            "end session",
            "quit",
            "exit",
            "done",
            "that's all",
        ]
        message_lower = message.lower().strip()
        return any(phrase in message_lower for phrase in exit_phrases)
