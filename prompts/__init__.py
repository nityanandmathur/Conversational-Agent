"""Prompts module for conversation templates."""

from .templates import (
    DISCOVERY_SYSTEM_PROMPT,
    PITCH_SYSTEM_PROMPT,
    OBJECTION_SYSTEM_PROMPT,
    EXTRACTION_PROMPT_TEMPLATE,
    build_pitch_prompt,
    build_objection_prompt,
)

__all__ = [
    "DISCOVERY_SYSTEM_PROMPT",
    "PITCH_SYSTEM_PROMPT",
    "OBJECTION_SYSTEM_PROMPT",
    "EXTRACTION_PROMPT_TEMPLATE",
    "build_pitch_prompt",
    "build_objection_prompt",
]
