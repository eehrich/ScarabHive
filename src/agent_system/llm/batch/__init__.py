"""The batch APIs of the LLM providers: answers within hours, at half the price and with rate
limits of their own (docs/llm_batch_api.md).

`BatchLLMClient` is what an agent calls; the `BatchQueueManager` behind it collects the requests
and hands the answers back. Each provider's side, a `BatchProviderClient`, lives in its LLM plugin
and is found through agent_system.llm.registry.get_batch_backend().
"""

from .base import BatchNotFoundError, BatchProviderClient
from .queue_manager import BatchQueueManager
from .models import BatchJob, BatchRequest, BatchStatus
from .batch_client import BatchLLMClient

__all__ = [
    "BatchNotFoundError",
    "BatchProviderClient",
    "BatchQueueManager",
    "BatchLLMClient",
    "BatchJob",
    "BatchRequest",
    "BatchStatus",
]
