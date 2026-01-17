"""
Memory store for persisting and retrieving user memory.
"""

import json
import os
from typing import Optional
from datetime import datetime

from .schema import UserMemory


class MemoryStore:
    """
    Handles persistence of user memory to JSON files.
    Simple file-based storage for the demo.
    """

    def __init__(self, storage_path: str):
        """
        Initialize the memory store.

        Args:
            storage_path: Path to the JSON file for storage
        """
        self.storage_path = storage_path
        self._ensure_directory()

    def _ensure_directory(self) -> None:
        """Ensure the storage directory exists."""
        directory = os.path.dirname(self.storage_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)

    def load(self, user_id: str = "default") -> UserMemory:
        """
        Load user memory from storage.

        Args:
            user_id: The user ID to load

        Returns:
            UserMemory object (new if not found)
        """
        if not os.path.exists(self.storage_path):
            memory = UserMemory(user_id=user_id)
            return memory

        try:
            with open(self.storage_path, "r") as f:
                data = json.load(f)

            # Handle multi-user storage
            if isinstance(data, dict) and "users" in data:
                if user_id in data["users"]:
                    return UserMemory.from_dict(data["users"][user_id])
                return UserMemory(user_id=user_id)

            # Single user storage
            return UserMemory.from_dict(data)

        except (json.JSONDecodeError, KeyError) as e:
            print(f"Warning: Could not load memory from {self.storage_path}: {e}")
            return UserMemory(user_id=user_id)

    def save(self, memory: UserMemory) -> None:
        """
        Save user memory to storage.

        Args:
            memory: The UserMemory object to save
        """
        memory.updated_at = datetime.now().isoformat()

        # Save as single user for simplicity in demo
        with open(self.storage_path, "w") as f:
            json.dump(memory.to_dict(), f, indent=2)

    def update_session(self, memory: UserMemory, session_num: int) -> None:
        """
        Update memory after a session completes.

        Args:
            memory: The memory to update
            session_num: The session number that completed
        """
        if session_num not in memory.meta.sessions_completed:
            memory.meta.sessions_completed.append(session_num)

        memory.meta.last_session_date = datetime.now().isoformat()

        # Update conversion stage
        if session_num == 1:
            memory.meta.conversion_stage = "discovery"
        elif session_num == 2:
            memory.meta.conversion_stage = "pitched"
        elif session_num == 3:
            memory.meta.conversion_stage = "objection_handling"

        # Recompute implications with latest data
        memory.compute_implications()

        self.save(memory)

    def clear(self) -> None:
        """Clear all stored memory."""
        if os.path.exists(self.storage_path):
            os.remove(self.storage_path)

    def exists(self, user_id: str = "default") -> bool:
        """Check if memory exists for a user."""
        if not os.path.exists(self.storage_path):
            return False

        try:
            memory = self.load(user_id)
            return len(memory.meta.sessions_completed) > 0
        except Exception:
            return False

    def get_memory_stats(self, memory: UserMemory) -> dict:
        """Get statistics about the stored memory for evaluation."""
        import sys

        json_str = memory.to_json()
        compact_summary = memory.to_compact_summary()

        return {
            "total_json_bytes": len(json_str.encode()),
            "compact_summary_chars": len(compact_summary),
            "sessions_completed": memory.meta.sessions_completed,
            "has_spending_data": memory.spending.weekly_spend_estimate is not None,
            "has_psychology_data": any(
                [
                    memory.psychology.budget_conscious,
                    memory.psychology.fee_sensitivity,
                    memory.psychology.overspending_anxiety,
                ]
            ),
            "objections_stored": len(memory.known_objections),
            "implications_computed": memory.implications.annual_cashback_estimate
            is not None,
        }
