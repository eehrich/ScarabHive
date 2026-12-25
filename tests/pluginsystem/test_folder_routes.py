"""The folder picker's route (agent_system/plugins/folder_routes.py): which folders of the server a panel may list.

A stand-in web class on FolderRoutes behind a plain FastAPI app -- no auth configured, so the admin gate lets the
local owner through (agent_tasks.admin_of answers "local").
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from agent_system.plugins import folder_routes
from agent_system.plugins.folder_routes import FolderRoutes
from agent_system.utils import path_sandbox


class Web(FolderRoutes):
    def __init__(self, roots):
        self.roots = roots

    def folder_roots(self):
        return self.roots


def client_for(roots, web=Web) -> TestClient:
    app = FastAPI()
    app.state.config = SimpleNamespace(auth=SimpleNamespace(enabled=False))
    app.get("/p/dirs")(web(roots).get_dirs)
    return TestClient(app)


def names(answer: dict) -> list[str]:
    return [one["name"] for one in answer["dirs"]]


def test_the_top_lists_the_roots_that_exist_only(tmp_path):
    there = tmp_path / "projects"
    there.mkdir()

    answer = client_for([there, tmp_path / "missing"]).get("/p/dirs").json()

    assert answer == {"path": "", "parent": None, "dirs": [{"name": str(there.resolve()), "path": str(there.resolve())}],
                      "truncated": False}


def test_a_root_inside_another_opens_though_its_name_starts_with_a_dot(tmp_path):
    outer = tmp_path / "a"
    inner = outer / ".x"
    (inner / "work").mkdir(parents=True)

    answer = client_for([outer, inner]).get("/p/dirs", params={"path": str(inner.resolve())})

    assert answer.status_code == 200 and names(answer.json()) == ["work"]


@pytest.mark.parametrize("refused", ["is_dir", "stat"])
def test_a_folder_it_has_no_right_to_look_at_is_left_out_not_an_error(tmp_path, monkeypatch, refused):
    (tmp_path / "open").mkdir()
    real = os.scandir

    class Closed:
        """A folder as scandir gives it, whose one question or other the file system refuses."""
        name, path = "closed", str(tmp_path / "closed")

        def is_dir(self):
            if refused == "is_dir":
                raise PermissionError(13, "Permission denied", self.path)
            return True

        def is_symlink(self):
            return False

        def stat(self, follow_symlinks=True):
            raise PermissionError(13, "Permission denied", self.path)

    target = str(tmp_path.resolve())
    monkeypatch.setattr(
        folder_routes.os,
        "scandir",
        lambda folder=".": [Closed(), *real(folder)]
        if not isinstance(folder, int) and os.fspath(folder) == target
        else real(folder),
    )

    answer = client_for([tmp_path]).get("/p/dirs", params={"path": str(tmp_path.resolve())})

    assert answer.status_code == 200 and names(answer.json()) == ["open"]


def test_with_no_root_there_the_refusal_names_the_setting_a_plugin_gives(tmp_path):
    class Named(Web):
        folders_setting = "some_plugin.some_setting"

    answer = client_for([tmp_path / "missing"], Named).get("/p/dirs")

    assert answer.status_code == 422 and "some_plugin.some_setting" in answer.json()["detail"]


def test_with_no_root_there_the_top_is_refused_naming_the_roots(tmp_path):
    client = client_for([tmp_path / "first", tmp_path / "second"])

    english = client.get("/p/dirs")
    german = client.get("/p/dirs", headers={"Accept-Language": "de-DE,de;q=0.9"})

    assert english.status_code == 422 and german.status_code == 422
    for answer in (english, german):
        detail = answer.json()["detail"]
        assert "first" in detail and "second" in detail, detail
    assert english.json()["detail"].startswith("None of the allowed folders exists")
    assert german.json()["detail"].startswith("Keiner der erlaubten Ordner existiert")


def test_a_folder_outside_the_roots_is_refused(tmp_path):
    root = tmp_path / "root"
    elsewhere = tmp_path / "elsewhere"
    root.mkdir()
    elsewhere.mkdir()

    answer = client_for([root]).get("/p/dirs", params={"path": str(elsewhere)})

    assert answer.status_code == 422
    assert "outside the allowed directories" in answer.json()["detail"]


def test_a_folder_lists_its_folders_and_leaves_hidden_and_private_ones_and_files_out(tmp_path, monkeypatch):
    root = tmp_path / "root"
    for name in ("beta", "Alpha", ".git", "sessions"):
        (root / name).mkdir(parents=True)
    (root / "notes.txt").write_text("a file", encoding="utf-8")
    # the installation's private folders, here: root/sessions
    monkeypatch.setattr(path_sandbox, "private_places",
                        lambda: (tmp_path / "config", tmp_path / "users.db", (root / "sessions",)))

    answer = client_for([root]).get("/p/dirs", params={"path": str(root)}).json()

    assert names(answer) == ["Alpha", "beta"]
    assert answer["path"] == str(root.resolve()) and answer["parent"] == "" and answer["truncated"] is False
    nested = client_for([root]).get("/p/dirs", params={"path": answer["dirs"][0]["path"]}).json()
    assert nested["parent"] == str(root.resolve()) and nested["dirs"] == []


def test_a_hidden_folder_is_not_entered_by_its_path_either(tmp_path):
    root = tmp_path / "root"
    (root / ".git" / "objects").mkdir(parents=True)
    client = client_for([root])
    for hidden in (root / ".git", root / ".git" / "objects"):
        refused = client.get("/p/dirs", params={"path": str(hidden)})
        assert refused.status_code == 422 and "hidden" in refused.json()["detail"], refused.text


@pytest.mark.skipif(os.name != "nt", reason="a junction is a Windows link")
def test_a_junction_into_a_private_folder_is_left_out(tmp_path, monkeypatch):
    """A junction is no symlink to DirEntry: it is judged where it leads, not by its own name."""
    import _winapi

    root = tmp_path / "root"
    (root / "sessions").mkdir(parents=True)
    (root / "open").mkdir()
    _winapi.CreateJunction(str(root / "sessions"), str(root / "shortcut"))
    monkeypatch.setattr(path_sandbox, "private_places",
                        lambda: (tmp_path / "config", tmp_path / "users.db", (root / "sessions",)))

    assert names(client_for([root]).get("/p/dirs", params={"path": str(root)}).json()) == ["open"]


def test_a_link_out_of_the_roots_is_left_out(tmp_path):
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    (root / "inside").mkdir(parents=True)
    outside.mkdir()
    try:
        os.symlink(outside, root / "link", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this machine does not let the test make a symlink")

    answer = client_for([root]).get("/p/dirs", params={"path": str(root)}).json()

    assert names(answer) == ["inside"]


def test_a_long_folder_is_cut_at_the_cap_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(folder_routes, "MAX_DIRS", 3)
    full, over = tmp_path / "full", tmp_path / "over"
    for name in ("a", "b", "c"):
        (full / name).mkdir(parents=True)
    for name in ("a", "b", "c", "d", "e"):
        (over / name).mkdir(parents=True)
    client = client_for([full, over])

    exactly = client.get("/p/dirs", params={"path": str(full)}).json()
    cut = client.get("/p/dirs", params={"path": str(over)}).json()

    assert names(exactly) == ["a", "b", "c"] and exactly["truncated"] is False
    assert names(cut) == ["a", "b", "c"] and cut["truncated"] is True


def test_a_path_that_is_no_folder_is_refused(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "notes.txt").write_text("a file", encoding="utf-8")

    answer = client_for([root]).get("/p/dirs", params={"path": str(root / "notes.txt")})

    assert answer.status_code == 422 and "No such folder" in answer.json()["detail"]


def test_a_sandbox_of_the_plugin_serves_as_the_roots(tmp_path):
    root = tmp_path / "root"
    (root / "one").mkdir(parents=True)
    sandbox = path_sandbox.PathSandbox.from_config([str(root)], base=tmp_path)

    answer = client_for(sandbox).get("/p/dirs", params={"path": str(root)}).json()

    assert names(answer) == ["one"]


def test_the_listing_asks_for_an_admin(tmp_path, monkeypatch):
    async def refuse(request):
        raise HTTPException(status_code=403, detail="Admin privileges required")

    monkeypatch.setattr(folder_routes, "admin_of", refuse)
    (tmp_path / "root").mkdir()

    assert client_for([tmp_path / "root"]).get("/p/dirs").status_code == 403


def test_with_files_a_folder_lists_its_files_too_and_leaves_hidden_ones_out(tmp_path):
    root = tmp_path / "root"
    (root / "sub").mkdir(parents=True)
    (root / "report.pdf").write_text("pdf", encoding="utf-8")
    (root / "a.txt").write_text("text", encoding="utf-8")
    (root / ".secret").write_text("hidden", encoding="utf-8")

    plain = client_for([root]).get("/p/dirs", params={"path": str(root)}).json()
    assert "files" not in plain, "a folder picker gets folders only"
    answer = client_for([root]).get("/p/dirs", params={"path": str(root), "files": "true"}).json()
    assert names(answer) == ["sub"]
    assert [(one["name"], one["size"]) for one in answer["files"]] == [("a.txt", 4), ("report.pdf", 3)]
    assert answer["files"][1]["path"] == str(root.resolve() / "report.pdf")
    top = client_for([root]).get("/p/dirs", params={"files": "true"}).json()
    assert top["files"] == [], "the top lists the roots, no files"


def test_with_files_a_link_to_a_file_out_of_the_roots_is_left_out(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside.txt"
    root.mkdir()
    outside.write_text("out", encoding="utf-8")
    (root / "in.txt").write_text("in", encoding="utf-8")
    try:
        (root / "out.txt").symlink_to(outside)
    except OSError:
        pytest.skip("this system makes no symbolic links")
    answer = client_for([root]).get("/p/dirs", params={"path": str(root), "files": "true"}).json()
    assert [one["name"] for one in answer["files"]] == ["in.txt"]


def test_with_files_the_installations_private_files_are_left_out(tmp_path, monkeypatch):
    """The secrets beside the config and the user store with its companions: a file picker never names them."""
    root = tmp_path / "root"
    (root / "config").mkdir(parents=True)
    for name in ("users.db", "users.db-wal", "notes.txt", "config/local.env", "config/llm.yaml"):
        (root / name).write_text("x", encoding="utf-8")
    monkeypatch.setattr(path_sandbox, "private_places", lambda: (root / "config", root / "users.db", ()))

    top = client_for([root]).get("/p/dirs", params={"path": str(root), "files": "true"}).json()
    assert [one["name"] for one in top["files"]] == ["notes.txt"]
    config = client_for([root]).get("/p/dirs", params={"path": str(root / "config"), "files": "true"}).json()
    assert [one["name"] for one in config["files"]] == ["llm.yaml"]


def test_with_files_a_link_to_a_file_in_the_roots_shows_the_size_of_that_file(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "target.txt").write_text("twelve bytes", encoding="utf-8")
    try:
        (root / "link.txt").symlink_to(root / "target.txt")
    except OSError:
        pytest.skip("this system makes no symbolic links")
    answer = client_for([root]).get("/p/dirs", params={"path": str(root), "files": "true"}).json()
    assert [(one["name"], one["size"]) for one in answer["files"]] == [("link.txt", 12), ("target.txt", 12)]
