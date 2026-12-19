"""Gemini's request size limit: estimating the size of ``contents`` and compacting them under it."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Tuple


# one logger for the Gemini utilities, as before the split
logger = logging.getLogger("plugins.llm_gemini.gemini_utils")


# Gemini API has a 100MB request size limit
GEMINI_MAX_REQUEST_BYTES = 100 * 1024 * 1024  # 100 MB
GEMINI_TARGET_REQUEST_BYTES = 80 * 1024 * 1024  # 80 MB target after compaction


def estimate_contents_bytes(contents: List[Dict[str, Any]]) -> int:
    """Estimate the total size of Gemini contents in bytes.
    
    This is used to check against Gemini's 100MB request size limit.
    
    Args:
        contents: List of Gemini content dicts with role and parts
        
    Returns:
        Estimated size in bytes
    """
    total_bytes = 0
    
    for content in contents:
        # Role overhead
        role = content.get("role", "")
        total_bytes += len(role) + 20  # JSON structure overhead
        
        parts = content.get("parts", [])
        for part in parts:
            if not isinstance(part, dict):
                continue
                
            # Text parts
            if "text" in part:
                text = part["text"]
                total_bytes += len(text.encode('utf-8')) if isinstance(text, str) else 0
            
            # Inline data (images, audio)
            if "inlineData" in part:
                inline_data = part["inlineData"]
                if isinstance(inline_data, dict):
                    data = inline_data.get("data", "")
                    total_bytes += len(data) if isinstance(data, str) else 0
            
            # Function calls/responses
            if "functionCall" in part:
                total_bytes += len(json.dumps(part["functionCall"]))
            if "functionResponse" in part:
                total_bytes += len(json.dumps(part["functionResponse"]))
    
    return total_bytes


def compact_contents_for_byte_limit(
    contents: List[Dict[str, Any]],
    max_bytes: int = GEMINI_MAX_REQUEST_BYTES,
    target_bytes: int = GEMINI_TARGET_REQUEST_BYTES
) -> Tuple[List[Dict[str, Any]], int]:
    """Compact Gemini contents by replacing old inline data with text placeholders.
    
    This is a fallback mechanism when Context Engineer's compaction wasn't enough
    or isn't enabled. It removes inline data from oldest messages first until
    the request size is under the target.
    
    Args:
        contents: List of Gemini content dicts
        max_bytes: Maximum bytes before compaction triggers
        target_bytes: Target bytes after compaction
        
    Returns:
        (compacted_contents, bytes_removed) tuple
    """
    current_bytes = estimate_contents_bytes(contents)
    
    if current_bytes <= max_bytes:
        return contents, 0
    
    logger.warning(
        f"[Gemini] Request size {current_bytes / (1024*1024):.1f}MB exceeds "
        f"{max_bytes / (1024*1024):.1f}MB limit. Compacting inline data..."
    )
    
    # Deep copy to avoid mutating original
    import copy
    compacted = copy.deepcopy(contents)
    
    bytes_removed = 0
    
    # Collect all inline data with their locations and sizes
    # Format: (content_idx, part_idx, size, mime_type)
    inline_data_items: List[Tuple[int, int, int, str]] = []
    
    for content_idx, content in enumerate(compacted):
        parts = content.get("parts", [])
        for part_idx, part in enumerate(parts):
            if isinstance(part, dict) and "inlineData" in part:
                inline_data = part["inlineData"]
                if isinstance(inline_data, dict):
                    data = inline_data.get("data", "")
                    size = len(data) if isinstance(data, str) else 0
                    mime_type = inline_data.get("mimeType", "unknown")
                    if size > 0:
                        inline_data_items.append((content_idx, part_idx, size, mime_type))
    
    if not inline_data_items:
        logger.warning("[Gemini] No inline data found to compact")
        return compacted, 0
    
    # Sort by content index (oldest first) - we want to remove oldest data first
    # Keep last 2 content blocks protected
    protected_indices = set(range(max(0, len(compacted) - 2), len(compacted)))
    
    # Filter to only include items from non-protected content blocks
    compactable_items = [
        item for item in inline_data_items 
        if item[0] not in protected_indices
    ]
    
    # Sort by content index (oldest first)
    compactable_items.sort(key=lambda x: x[0])
    
    # Remove inline data until we're under target
    for content_idx, part_idx, size, mime_type in compactable_items:
        if current_bytes <= target_bytes:
            break
        
        # Replace inline data with text placeholder
        part = compacted[content_idx]["parts"][part_idx]
        media_type = mime_type.split("/")[0] if "/" in mime_type else "media"
        
        placeholder = {
            "text": f"[{media_type.title()} removed: {mime_type}, {size / 1024:.0f}KB - "
                    f"compacted to reduce request size]"
        }
        compacted[content_idx]["parts"][part_idx] = placeholder
        
        bytes_removed += size
        current_bytes -= size
        
        logger.debug(
            f"[Gemini] Compacted {mime_type} ({size / 1024:.0f}KB) at content[{content_idx}]"
        )
    
    if bytes_removed > 0:
        logger.info(
            f"[Gemini] Compacted {bytes_removed / (1024*1024):.1f}MB of inline data. "
            f"New size: {current_bytes / (1024*1024):.1f}MB"
        )
    
    return compacted, bytes_removed
