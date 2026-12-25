from importlib import metadata

from agent_system.plugins import discovery as plugins


class DummyEP:
    def __init__(self, name, group, load_callable):
        self.name = name
        self.group = group
        self._load = load_callable

    def load(self):
        return self._load

    def matches(self, group):
        return group == self.group


def test_plugins_discover_entrypoint_plugins(monkeypatch):
    called = {}

    def factory(cfg=None):
        called['ok'] = True
        return 'server'

    fake_eps = metadata.EntryPoints([DummyEP('dummy', 'agent_system.tool_plugins', factory),
                                     DummyEP('other', 'somebody.elses_plugins', factory)])
    monkeypatch.setattr(metadata, 'entry_points', lambda: fake_eps)

    found = plugins.discover_entrypoint_plugins(group='agent_system.tool_plugins')
    # Should expose the factory under the entrypoint name
    assert set(found) == {'dummy'}
    server = found['dummy']()
    assert server == 'server'


def test_an_entry_point_that_is_no_factory_is_a_failure(monkeypatch):
    entry_points = metadata.EntryPoints([DummyEP('constant', 'agent_system.tool_plugins', 'a string')])
    monkeypatch.setattr(metadata, 'entry_points', lambda: entry_points)
    failures = {}
    assert plugins.discover_entrypoint_plugins(failures=failures) == {}
    assert failures['constant'].startswith('TypeError')
