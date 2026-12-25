"""GET /api/health and /api/version, open without a login."""
from fastapi import APIRouter, Depends

from .. import __version__
from .dependencies import get_config_optional

router = APIRouter()


@router.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok", "service": "agent-system-api"}


@router.get("/api/version")
async def get_version(config=Depends(get_config_optional)):
    """Version information: the framework version config.yaml declares."""
    return {
        "version": config.version if config else __version__,
        "api_version": "v1",
        "service": "agent-system"
    }
