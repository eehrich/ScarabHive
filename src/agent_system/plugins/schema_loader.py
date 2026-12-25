"""The path plugins import the schema loader from; it lives in ``core/schema_loader.py``."""
from ..core.schema_loader import load_schema_from_dir

__all__ = ["load_schema_from_dir"]
