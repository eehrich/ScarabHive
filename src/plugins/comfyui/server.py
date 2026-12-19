"""ComfyUI Plugin Server.

tool server for executing ComfyUI workflows with web monitoring interface."""

from __future__ import annotations

from .runs import RunOps


class ComfyUIServer(RunOps):
    """Tool server for ComfyUI workflow execution, composed of its operation families.

    Layers, each on the one before: base.py (configuration, server pool, output directories),
    maintenance.py (startup sync, cleanup), outputs.py (results, loading) and uploads.py (images
    a workflow needs on the server), runs.py (the workflow tool). Also a web UI for job monitoring.
    """


# Plugin factory for discovery
PLUGIN_FACTORY = ComfyUIServer
