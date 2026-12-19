"""Context Summarizer Plugin - Intelligent context reduction using LLM.

This plugin uses LLM to intelligently summarize older conversation messages,
reducing context size while preserving key information and decisions."""

from __future__ import annotations

from .summarize import SummarizeHook


class ContextSummarizerPlugin(SummarizeHook):
    """Schema-based plugin for intelligent context summarization.
    
    Uses LLM to create concise summaries of older messages when context
    exceeds configured token limits. Preserves recent messages and system
    messages while summarizing older conversation history.
    
    Configuration is loaded from schema.yaml.

    Layers: base.py (config, history, summarizer LLM); tokens.py; messages.py, on it
    summarizing.py; summarize.py (the hook) on both. usage.py reads the usage tracker.
    """
