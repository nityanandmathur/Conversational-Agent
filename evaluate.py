"""
Evaluation script for measuring token efficiency and response quality.
"""

import asyncio
import json
import time
from typing import List, Dict

from main import SalesAgent
from memory import UserMemory


def measure_token_efficiency(metrics: dict) -> dict:
    """Analyze token efficiency from session metrics."""
    session3_metrics = None
    for m in metrics.get("session_metrics", []):
        if m.get("session") == 3:
            session3_metrics = m
            break

    if not session3_metrics:
        return {"error": "Session 3 not found"}

    total_tokens = session3_metrics.get("total_tokens", 0)
    latency_ms = session3_metrics.get("avg_latency_ms", 0)

    # Evaluate against targets
    token_rating = (
        "excellent"
        if total_tokens < 2000
        else "good" if total_tokens < 5000 else "needs_work"
    )
    latency_rating = (
        "excellent"
        if latency_ms < 100
        else "good" if latency_ms < 500 else "needs_work"
    )

    return {
        "session_3_tokens": total_tokens,
        "session_3_latency_ms": latency_ms,
        "token_rating": token_rating,
        "latency_rating": latency_rating,
        "token_target": "<2,000",
        "latency_target": "<100ms",
    }


def evaluate_response_quality(response: str, context: dict) -> dict:
    """Evaluate response quality based on challenge criteria."""

    quality_scores = {
        "natural_language": 0,
        "uses_numbers": 0,
        "personalized": 0,
        "no_verbatim_quotes": 0,
        "contextual_math": 0,
    }

    response_lower = response.lower()

    # Check for natural language (no robotic phrases)
    robotic_phrases = ["you mentioned", "you said", "as you stated", "according to"]
    if not any(phrase in response_lower for phrase in robotic_phrases):
        quality_scores["no_verbatim_quotes"] = 1
        quality_scores["natural_language"] = 1

    # Check for number usage
    if any(char.isdigit() for char in response):
        quality_scores["uses_numbers"] = 1

    # Check for currency/math
    if "₹" in response or "%" in response:
        quality_scores["contextual_math"] = 1

    # Check for personalization (references to their situation)
    if context.get("weekly_spend") and str(int(context["weekly_spend"])) in response:
        quality_scores["personalized"] = 1

    total_score = sum(quality_scores.values())
    max_score = len(quality_scores)

    return {
        "scores": quality_scores,
        "total": total_score,
        "max": max_score,
        "percentage": round(total_score / max_score * 100, 1),
    }


async def run_evaluation():
    """Run full evaluation of the system."""

    print("\n" + "=" * 70)
    print("CONVERSATIONAL MEMORY SYSTEM EVALUATION")
    print("=" * 70)

    # Create agent with mock mode
    agent = SalesAgent(mock_mode=True)

    # Run through all sessions
    print("\nRunning Session 1 (Discovery)...")
    await agent.start_session(1)
    session1_inputs = [
        "I order from Swiggy about 3-4 times a week",
        "Usually spend around 300-400 per order",
        "I live alone in Bangalore, work in tech",
        "I'm budget conscious but food delivery is convenient",
        "bye",
    ]
    for msg in session1_inputs:
        await agent.chat(msg)

    print("\nRunning Session 2 (Pitch)...")
    await agent.start_session(2)
    session2_inputs = ["Sure, tell me more", "What about the fee?", "bye"]
    for msg in session2_inputs:
        await agent.chat(msg)

    print("\nRunning Session 3 (Objection Handling)...")
    await agent.start_session(3)

    # Time the session 3 response
    start_time = time.time()

    objection = "The ₹500 annual fee seems high to me"
    response = await agent.chat(objection)

    response_time = (time.time() - start_time) * 1000

    session3_inputs = ["I already have too many cards", "bye"]
    for msg in session3_inputs:
        await agent.chat(msg)

    # Get metrics
    metrics = agent.get_evaluation_metrics()

    # Analyze token efficiency
    print("\n" + "-" * 50)
    print("TOKEN EFFICIENCY ANALYSIS")
    print("-" * 50)
    efficiency = measure_token_efficiency(metrics)
    print(json.dumps(efficiency, indent=2))

    # Analyze response quality
    print("\n" + "-" * 50)
    print("RESPONSE QUALITY ANALYSIS")
    print("-" * 50)
    quality = evaluate_response_quality(response, agent.memory.get_pitch_context())
    print(f"Objection: {objection}")
    print(f"Response: {response}")
    print(f"\nQuality Scores: {json.dumps(quality, indent=2)}")

    # Memory summary
    print("\n" + "-" * 50)
    print("MEMORY EFFICIENCY")
    print("-" * 50)
    print(f"Compact Summary ({len(agent.get_memory_summary())} chars):")
    print(agent.get_memory_summary())

    # Architecture summary
    print("\n" + "-" * 50)
    print("ARCHITECTURAL DECISIONS")
    print("-" * 50)
    print(
        """
Storage-Time Intelligence:
- Extracted structured facts (orders/week, avg value)
- Computed implications (weekly/annual cashback, fee waiver status)
- Stored psychological signals (budget-conscious, fee-sensitive)
- Pre-computed numbers for instant objection handling

Retrieval Strategy:
- ColBERT embeddings for objection pattern matching
- Selective retrieval (top-2) not full dump
- Keyword fallback for speed

Inference-Time Efficiency:
- Pre-computed context injected into prompt
- No raw conversation storage
- Minimal reasoning required at response time
    """
    )

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(run_evaluation())
