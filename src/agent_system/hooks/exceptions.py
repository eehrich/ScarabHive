"""Hook system exception classes."""


class CircularDependencyError(Exception):
    """The order specs of the hooks contradict each other."""
