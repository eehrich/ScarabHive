"""Streaming utilities: loop detection, thinking progress, the content-filter reason and the usage
of a response."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from plugins.llm_common.refusal import refusal_reason

# Constants for loop detection
DEFAULT_MAX_RECENT_CHUNKS = 20  # Keep last N chunks for pattern detection
DEFAULT_MIN_REPETITIONS_FOR_LOOP = 5  # Need N identical chunks to confirm loop
DEFAULT_MAX_CONSECUTIVE_THOUGHT_CHUNKS = 100  # ~200-300s of pure thinking = likely stuck


class StreamingLoopDetector:
    """Detect repetitive patterns in streaming text that indicate infinite loops.
    
    Used by Gemini clients to detect when the model gets stuck repeating the
    same text in thinking mode, which often leads to MAX_TOKENS exhaustion.
    
    Usage:
        detector = StreamingLoopDetector()
        for chunk in stream:
            if detector.check_for_loop(chunk.text):
                raise RuntimeError("Loop detected")
    """
    
    def __init__(
        self,
        max_recent_chunks: int = DEFAULT_MAX_RECENT_CHUNKS,
        min_repetitions: int = DEFAULT_MIN_REPETITIONS_FOR_LOOP,
        min_chunk_length: int = 20
    ):
        """Initialize loop detector.
        
        Args:
            max_recent_chunks: Number of recent chunks to track
            min_repetitions: Minimum repetitions to confirm loop
            min_chunk_length: Minimum chunk length to consider (avoids false positives)
        """
        self.max_recent_chunks = max_recent_chunks
        self.min_repetitions = min_repetitions
        self.min_chunk_length = min_chunk_length
        self.recent_chunks: List[str] = []
    
    def check_for_loop(self, text: str) -> Optional[Tuple[str, int]]:
        """Check if text indicates a repetitive loop pattern.
        
        Args:
            text: Text chunk to check
            
        Returns:
            Tuple of (repeated_text, count) if loop detected, None otherwise
        """
        if len(text) < self.min_chunk_length:
            return None
        
        # Normalize text for comparison
        normalized = text.strip().lower()
        self.recent_chunks.append(normalized)
        
        # Keep only last N chunks
        if len(self.recent_chunks) > self.max_recent_chunks:
            self.recent_chunks.pop(0)
        
        # Check for repetitive pattern
        if len(self.recent_chunks) >= self.min_repetitions:
            count = self.recent_chunks.count(normalized)
            if count >= self.min_repetitions:
                return (text[:80] + "..." if len(text) > 80 else text, count)
        
        return None
    
    def reset(self) -> None:
        """Reset the detector state."""
        self.recent_chunks = []


class ThinkingProgressTracker:
    """Track progress during streaming to detect infinite thinking loops.
    
    Tracks whether chunks contain "progress" (non-thought content or tool calls)
    and detects when the model is stuck producing only thought content.
    
    Usage:
        tracker = ThinkingProgressTracker()
        for chunk in stream:
            has_progress = chunk.has_tool_call or chunk.has_text_content
            if tracker.check_stuck(has_progress):
                raise RuntimeError("Stuck in thinking loop")
    """
    
    def __init__(
        self,
        max_consecutive_no_progress: int = DEFAULT_MAX_CONSECUTIVE_THOUGHT_CHUNKS
    ):
        """Initialize progress tracker.
        
        Args:
            max_consecutive_no_progress: Max chunks without progress before stuck
        """
        self.max_consecutive = max_consecutive_no_progress
        self.consecutive_no_progress = 0
    
    def check_stuck(self, has_progress: bool, has_finish_reason: bool = False) -> bool:
        """Check if stream is stuck without progress.
        
        Args:
            has_progress: Whether this chunk had meaningful progress
            has_finish_reason: Whether this chunk had a finish_reason
            
        Returns:
            True if stuck (exceeded max consecutive no-progress chunks)
        """
        if has_progress or has_finish_reason:
            self.consecutive_no_progress = 0
            return False
        
        self.consecutive_no_progress += 1
        return self.consecutive_no_progress >= self.max_consecutive
    
    def reset(self) -> None:
        """Reset the tracker state."""
        self.consecutive_no_progress = 0


# Gemini's finish reasons for an answer its safety filters stopped -- what OpenRouter
# reports as finish_reason "content_filter" for the same model.
_FILTER_FINISH_REASONS = frozenset({
    "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII",
    "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION"})


def content_filter_reason(response: Any) -> Optional[str]:
    """Why Gemini's filters stopped this response (a chunk or a whole answer), or None.

    The finish reason with the categories it blocked, or the prompt's block reason
    (``promptFeedback``: the prompt was refused before any candidate). The agent loop
    puts it into the content-filter error (plugins/llm_common/refusal.py). The REST shape, or the
    SDK's response object, which dumps to it.
    """
    if hasattr(response, "model_dump"):
        response = response.model_dump(mode="json", by_alias=True, exclude_none=True)
    if not isinstance(response, dict):
        return None
    candidates = response.get("candidates") or []
    candidate = candidates[0] if candidates and isinstance(candidates[0], dict) else {}
    finish = candidate.get("finishReason")
    if finish in _FILTER_FINISH_REASONS:
        blocked = ", ".join(str(rating.get("category")) for rating in candidate.get("safetyRatings") or []
                            if isinstance(rating, dict) and rating.get("blocked"))
        return refusal_reason(finish, candidate.get("finishMessage"), blocked)
    feedback = response.get("promptFeedback") or {}
    if isinstance(feedback, dict) and feedback.get("blockReason"):
        return refusal_reason(f"prompt {feedback['blockReason']}", feedback.get("blockReasonMessage"))
    return None


def extract_usage_from_metadata(usage_metadata: Any) -> Dict[str, Any]:
    """Gemini's usage metadata (SDK object, or a REST dict in either key style) in the
    OpenAI shape the core prices and reports.

    Gemini counts the thinking apart from the answer (``thoughtsTokenCount``) and bills it
    as output; ``completion_tokens`` is both, as on every other route, and the thinking is
    also given as ``completion_tokens_details.reasoning_tokens``. Leaving it out priced a
    thinking model's calls at the answer alone.
    """
    if not usage_metadata:
        return {}
    is_dict = isinstance(usage_metadata, dict)
    if not is_dict and not hasattr(usage_metadata, "prompt_token_count"):
        return {}

    def count(snake: str, camel: str) -> int:
        if is_dict:
            value = usage_metadata.get(snake, usage_metadata.get(camel))
        else:
            value = getattr(usage_metadata, snake, None)
        return value if isinstance(value, int) else 0  # None when unreported

    thoughts = count("thoughts_token_count", "thoughtsTokenCount")
    usage: Dict[str, Any] = {
        "prompt_tokens": count("prompt_token_count", "promptTokenCount"),
        "completion_tokens": count("candidates_token_count", "candidatesTokenCount") + thoughts,
        "total_tokens": count("total_token_count", "totalTokenCount"),
    }
    cached_tokens = count("cached_content_token_count", "cachedContentTokenCount")
    if cached_tokens > 0:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    if thoughts > 0:
        usage["completion_tokens_details"] = {"reasoning_tokens": thoughts}
    return usage
