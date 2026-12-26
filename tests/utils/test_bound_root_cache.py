"""BoundRoot keeps a sandbox per folder -- not one for every folder a server ever saw."""
from agent_system.utils import path_sandbox
from agent_system.utils.path_sandbox import BoundRoot


def test_the_sandboxes_kept_are_bounded_and_a_dropped_one_is_made_again(tmp_path, monkeypatch):
    monkeypatch.setattr(path_sandbox, "_HELD_FOLDERS", 3)
    made = []
    root = BoundRoot(server_name="fs", require_root=False, validate_folder=lambda raw, must_exist: tmp_path / raw,
                     make_held=lambda folder: made.append(folder.name) or folder.name)

    assert [root.held(tmp_path / name) for name in "abcd"] == list("abcd")
    assert len(root._held_cache) == 3
    assert root.held(tmp_path / "d") == "d" and made == list("abcd")        # kept
    assert root.held(tmp_path / "a") == "a" and made == [*"abcd", "a"]      # dropped, made again
