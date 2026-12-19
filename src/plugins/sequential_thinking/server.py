"""Sequential Thinking Tool Server implementation.

This module provides step-by-step reasoning tools for LLMs to break down
complex problems dynamically with support for branching and revision."""

from __future__ import annotations

from .prompt import ThinkingPrompt
from .tools import ThinkingTools


class SequentialThinkingServer(ThinkingTools, ThinkingPrompt):
    """Sequential Thinking tool server for step-by-step reasoning.
    
    This server provides:
    - sequentialthinking: Main reasoning tool with branching/revision support
    - clear_history: Clear session thought history
    - get_thought_summary: Get condensed summary of thought chain
    
    Features:
    - Dynamic problem breakdown with adaptive complexity
    - Branching to explore alternative approaches
    - Revision to refine previous thoughts
    - Session management with TTL cleanup
    - Memory limit enforcement

    Layers: models.py; base.py (config, sessions); thoughts.py, on it tools.py; prompt.py (hook).
    """
