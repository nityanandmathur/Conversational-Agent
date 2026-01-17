"""
Main orchestrator for the Conversational Memory Sales Agent.
Handles session flow, memory persistence, and evaluation.
"""

import asyncio
import argparse
import os
import json
import time
from typing import Optional

from config import DEFAULT_MEMORY_PATH, SESSION_CONFIGS, CARD
from memory import UserMemory, MemoryStore
from llm import MiniCPMClient
from sessions import Session1Discovery, Session2Pitch, Session3Objection


class SalesAgent:
    """
    The main sales agent orchestrator.

    Manages:
    - Session flow (1 → 2 → 3)
    - Memory persistence
    - Metrics collection
    """

    def __init__(
        self,
        memory_path: str = DEFAULT_MEMORY_PATH,
        api_base: Optional[str] = None,
        mock_mode: bool = False,
    ):
        """
        Initialize the sales agent.

        Args:
            memory_path: Path to store user memory
            api_base: LLM API base URL
            mock_mode: Use mock LLM for testing
        """
        self.memory_store = MemoryStore(memory_path)
        self.llm = MiniCPMClient(api_base=api_base, mock_mode=mock_mode)
        self.memory = self.memory_store.load()

        self._current_session = None
        self._session_metrics = []

    def get_available_session(self) -> int:
        """Get the next available session number."""
        completed = self.memory.meta.sessions_completed

        if 1 not in completed:
            return 1
        elif 2 not in completed:
            return 2
        elif 3 not in completed:
            return 3
        else:
            # All sessions completed, allow replay of session 3
            return 3

    async def start_session(self, session_num: Optional[int] = None) -> str:
        """
        Start a session.

        Args:
            session_num: Which session to start (auto-detect if None)

        Returns:
            The agent's opening message
        """
        if session_num is None:
            session_num = self.get_available_session()

        # Validate session progression
        if (
            session_num > 1
            and (session_num - 1) not in self.memory.meta.sessions_completed
        ):
            print(
                f"Warning: Session {session_num - 1} not completed. Running Session {session_num} anyway."
            )

        # Create appropriate session handler
        if session_num == 1:
            self._current_session = Session1Discovery(
                self.llm, self.memory_store, self.memory
            )
        elif session_num == 2:
            self._current_session = Session2Pitch(
                self.llm, self.memory_store, self.memory
            )
        elif session_num == 3:
            self._current_session = Session3Objection(
                self.llm, self.memory_store, self.memory
            )
        else:
            raise ValueError(f"Invalid session number: {session_num}")

        # Start the session
        opening = await self._current_session.start_session()

        print(f"\n{'='*60}")
        print(f"SESSION {session_num}: {self._current_session.session_name.upper()}")
        print(f"{'='*60}\n")

        return opening

    async def chat(self, user_message: str) -> str:
        """
        Send a message and get a response.

        Args:
            user_message: The user's message

        Returns:
            The agent's response
        """
        if self._current_session is None:
            await self.start_session()

        # Check for exit
        if self._current_session.is_exit_message(user_message):
            return await self._handle_session_end()

        response = await self._current_session.process_message(user_message)
        return response

    async def _handle_session_end(self) -> str:
        """Handle ending the current session."""
        memory, metrics = await self._current_session.end_session()
        self.memory = memory
        self._session_metrics.append(metrics)

        session_num = self._current_session.session_num

        # Summary message
        summary = f"\n--- Session {session_num} Complete ---\n"
        summary += f"Tokens used: {metrics.total_tokens}\n"
        summary += f"Average latency: {metrics.avg_latency_ms:.0f}ms\n"

        if session_num < 3:
            next_day = "Wednesday" if session_num == 1 else "Friday"
            summary += f"\nSee you on {next_day} for Session {session_num + 1}!"
        else:
            summary += (
                "\nThank you for your time! Let me know if you have any questions."
            )

        self._current_session = None
        return summary

    async def end_session(self) -> dict:
        """
        End the current session and get metrics.

        Returns:
            Session metrics dictionary
        """
        if self._current_session is None:
            return {"error": "No active session"}

        memory, metrics = await self._current_session.end_session()
        self.memory = memory
        self._session_metrics.append(metrics)

        self._current_session = None
        return metrics.to_dict()

    def get_memory_summary(self) -> str:
        """Get a readable summary of stored memory."""
        return self.memory.to_compact_summary()

    def get_evaluation_metrics(self) -> dict:
        """Get metrics for evaluation."""
        return {
            "sessions_completed": self.memory.meta.sessions_completed,
            "session_metrics": [m.to_dict() for m in self._session_metrics],
            "memory_stats": self.memory_store.get_memory_stats(self.memory),
            "memory_summary": self.memory.to_compact_summary(),
        }

    def reset(self) -> None:
        """Reset all memory and start fresh."""
        self.memory_store.clear()
        self.memory = UserMemory()
        self._current_session = None
        self._session_metrics = []


async def interactive_session(agent: SalesAgent, session_num: Optional[int] = None):
    """Run an interactive session."""

    # Start session
    opening = await agent.start_session(session_num)
    print(f"Agent: {opening}\n")

    # Chat loop
    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ["quit", "exit", "q"]:
                metrics = await agent.end_session()
                print(f"\nSession ended. Metrics: {json.dumps(metrics, indent=2)}")
                break

            response = await agent.chat(user_input)
            print(f"\nAgent: {response}\n")

            # Check if session naturally ended
            if agent._current_session is None:
                break

        except KeyboardInterrupt:
            print("\n\nSession interrupted.")
            await agent.end_session()
            break


async def run_demo():
    """Run a full demo of all three sessions."""

    print("\n" + "=" * 70)
    print("CONVERSATIONAL MEMORY SALES AGENT DEMO")
    print("HDFC Swiggy Credit Card")
    print("=" * 70)

    agent = SalesAgent(mock_mode=True)  # Use mock mode for demo

    # Session 1 Demo
    print("\n" + "-" * 50)
    print("SESSION 1: DISCOVERY (Monday)")
    print("-" * 50)

    opening = await agent.start_session(1)
    print(f"\nAgent: {opening}")

    # Simulated user responses for Session 1
    session1_responses = [
        "Yeah, I order from Swiggy pretty often, maybe 3-4 times a week",
        "Usually around 300-400 rupees per order, sometimes more if I'm ordering for friends",
        "I live alone in Bangalore, work in tech",
        "Yeah, I try to be careful with spending but food delivery adds up quickly",
        "I have an HDFC Regalia card right now, it's okay but nothing special for food",
        "Alright, sounds interesting. Let's talk more later",
    ]

    for response in session1_responses:
        print(f"\nYou: {response}")
        agent_response = await agent.chat(response)
        print(f"\nAgent: {agent_response}")

    await agent.end_session()

    # Show extracted memory
    print("\n" + "-" * 50)
    print("EXTRACTED MEMORY AFTER SESSION 1:")
    print("-" * 50)
    print(agent.get_memory_summary())

    # Session 2 Demo
    print("\n" + "-" * 50)
    print("SESSION 2: PITCH (Wednesday)")
    print("-" * 50)

    opening = await agent.start_session(2)
    print(f"\nAgent: {opening}")

    session2_responses = [
        "Sure, what do you have?",
        "Hmm, those numbers sound interesting. What's the catch?",
        "Okay, I'll think about it. What about the fee?",
    ]

    for response in session2_responses:
        print(f"\nYou: {response}")
        agent_response = await agent.chat(response)
        print(f"\nAgent: {agent_response}")

    await agent.end_session()

    # Session 3 Demo
    print("\n" + "-" * 50)
    print("SESSION 3: OBJECTION HANDLING (Friday)")
    print("-" * 50)

    opening = await agent.start_session(3)
    print(f"\nAgent: {opening}")

    session3_responses = [
        "Actually, I'm worried about the ₹500 annual fee",
        "I already have too many credit cards honestly",
        "Also concerned I might overspend with another card",
    ]

    for response in session3_responses:
        print(f"\nYou: {response}")
        agent_response = await agent.chat(response)
        print(f"\nAgent: {agent_response}")

    metrics = await agent.end_session()

    # Final evaluation
    print("\n" + "=" * 70)
    print("EVALUATION METRICS")
    print("=" * 70)

    eval_metrics = agent.get_evaluation_metrics()
    print(json.dumps(eval_metrics, indent=2))

    print("\n" + "=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="HDFC Swiggy Credit Card Sales Agent")
    parser.add_argument(
        "--session", "-s", type=int, choices=[1, 2, 3], help="Session number to run"
    )
    parser.add_argument(
        "--memory-file",
        "-m",
        type=str,
        default=DEFAULT_MEMORY_PATH,
        help="Path to memory file",
    )
    parser.add_argument(
        "--demo", action="store_true", help="Run full demo with simulated conversations"
    )
    parser.add_argument(
        "--reset", action="store_true", help="Reset memory and start fresh"
    )
    parser.add_argument(
        "--mock", action="store_true", help="Use mock LLM (for testing)"
    )
    parser.add_argument("--api-base", type=str, help="LLM API base URL")

    args = parser.parse_args()

    if args.demo:
        asyncio.run(run_demo())
        return

    # Create agent
    agent = SalesAgent(
        memory_path=args.memory_file, api_base=args.api_base, mock_mode=args.mock
    )

    if args.reset:
        agent.reset()
        print("Memory reset successfully.")
        return

    # Run interactive session
    asyncio.run(interactive_session(agent, args.session))


if __name__ == "__main__":
    main()
