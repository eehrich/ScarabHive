"""`BatchQueueManager` collects LLM requests, submits them as batch jobs and hands the answers back.

It is one object over one shared state (see ``core`` for why), its methods grouped by concern:

- ``core``: the state, the status reports to the waiting callers and the calls to the batch clients
- ``clients``: `BatchClientRegistry`, which client serves which provider
- ``submission``: queuing a request, the collection window, submitting a batch
- ``polling``: the polling loop, a job's status, retries
- ``outcome``: results, completing a job, cancellation
- ``manager``: `BatchQueueManager` itself -- start, the jobs of ended processes, stop, metrics
"""

from .manager import BatchQueueManager

__all__ = ["BatchQueueManager"]
