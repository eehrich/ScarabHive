import pytest

from plugins.llm_openai_compat.tests.compat_wire import Route, scripted


@pytest.fixture
def wire():
    """The scripted wire; a test sets its ``answers``."""
    with scripted() as wire:
        yield wire


@pytest.fixture(params=["chat", "responses"])
def route(request) -> Route:
    """Each of the two APIs in turn."""
    return Route(request.param)
