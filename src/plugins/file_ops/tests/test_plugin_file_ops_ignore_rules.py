"""The walk's reading of ignore files, held against git itself: ``git ls-files`` names the files it would track."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from plugins.file_ops.server import FileOpsServer

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is the referee")

#: case -> (its .gitignore, its files)
CASES = {
    "last rule wins": ("*.log\n!keep.log\nkeep.*\n!x/keep.log\n", "a.log keep.log keep.txt x/keep.log x/a.log"),
    "only python": ("*\n!*/\n!*.py\n", "a.py a.txt sub/b.py sub/b.txt sub/deep/c.py sub/deep/c.bin"),
    "only one folder": ("/*\n!/src/\n", "a.py src/b.py lib/c.py"),
    "a folder brought back, not its files": ("*.txt\n!docs\n", "docs/a.txt docs/a.md b.txt"),
    "a folder brought back by a slash": ("build/*\n!build/keep/\n", "build/a.txt build/keep/b.txt build/keep/deep/c.txt"),
    "a file in an ignored folder stays": ("data/\n!data/keep.txt\n", "data/keep.txt data/x.txt b.txt"),
    "a folder rule and a file": ("thing/\n", "thing sub/thing/a"),
    "bom": (b"\xef\xbb\xbf*.log\n*.tmp\n", "a.log a.tmp a.txt"),
    "crlf": (b"*.log\r\n/dist/\r\n!keep.log\r\n", "a.log keep.log dist/a.txt x/dist/a.txt"),
    "a lone !": ("*.log\n!\n*.tmp\n", "a.log a.tmp a.txt"),
    "an open class": ("*.log\nfoo[\n*.tmp\n", "a.log a.tmp foo[ foo"),
    "a reversed range": ("*.log\nfoo[z-a]\n*.tmp\n", "a.log a.tmp fooz a.txt"),
    "a trailing backslash": ("*.log\nbin\\Debug\\\n*.tmp\n", "a.log a.tmp bin/Debug/a a.txt"),
    "slashes alone": ("*.log\n//\n/\n*.tmp\n", "a.log a.tmp a.txt x/a.txt"),
    "a slash inside anchors": ("doc/frotz\nfoo/*.txt\n", "doc/frotz/a a/doc/frotz/a foo/a.txt x/foo/a.txt foo/deep/a.txt"),
    "two stars": ("**/foo\nabc/**\na/**/b\nx**y\n", "foo q/foo/f abc/x abc/y/z q/abc/y a/b/1 a/x/b/1 a/x/y/b/1 xay q/xy"),
    "three stars": ("a/***/b\n", "a/b a/x/b a/x/y/b"),
    "blanks and escapes": ("a.txt   \nmy file.txt\n\\#hash\n\\!bang\n#note\nb\\ \n", "a.txt@my file.txt@#hash@!bang@#note@b"),
    "classes": ("a?.txt\n[bc].txt\n[!d]x.txt\n[^d]y.txt\n[]a]z.txt\n[a-c-e]w.txt\n",
                "ab.txt a.txt b.txt c.txt dx.txt ex.txt dy.txt ey.txt ]z.txt az.txt bz.txt bw.txt -w.txt dw.txt"),
    "a class takes no slash": ("a[+-9]b\n", "a/b a5b"),
    "braces are characters": ("*.{log,tmp}\n", "a.log a.tmp a.{log,tmp}"),
    "case": ("*.LOG\nBuild/\n", "a.log b.LOG build/x sub/Build/x"),
    "latin-1": ("gr\u00f6\u00dfe.txt\n\u00f6*\n*.log\n".encode("latin-1"), "gr\u00f6\u00dfe.txt a.log a.txt"),
    "utf-8": ("gr\u00f6\u00dfe.txt\n", "gr\u00f6\u00dfe.txt a.txt"),
    "a carriage return is no line end": (b"*.log\r*.tmp\nb.txt\n", "a.log a.tmp b.txt"),
}
#: Rules in a second file, below: case -> {file: rules}
BELOW = {
    "a file rule below": ("*.log\n", "x/a.log x/b.log a.log", {"x/.gitignore": "!a.log\n"}),
    "a folder rule below": ("*.txt\n", "x/logs/a.txt x/logs/a.md", {"x/.gitignore": "!logs/\n"}),
    "a folder ignored above": ("cache\n", "x/cache/a.txt cache/a.txt", {"x/.gitignore": "!cache\n"}),
}


def _split(files: str) -> list[str]:
    return files.split("@" if "@" in files else " ")


async def test_the_walk_shows_what_git_would_track(tmp_path):
    root = tmp_path / "repo"
    everything = {**{name: (rules, files, {}) for name, (rules, files) in CASES.items()}, **BELOW}
    folders = {name: f"case{index}" for index, name in enumerate(everything)}
    for name, (rules, files, below) in everything.items():
        for file, content in {**dict.fromkeys(_split(files), "x"), ".gitignore": rules, **below}.items():
            path = root / folders[name] / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    subprocess.run(["git", "init", "-q", str(root)], check=True, env=env)
    listed = subprocess.run(["git", "-c", "core.ignorecase=false", "ls-files", "-o", "--exclude-standard", "-z"],
                            cwd=root, env=env, check=True, capture_output=True).stdout.decode("utf-8").split("\0")
    config = ToolServerConfig(type="file_ops", enabled=True)
    config.allowed_directories = [str(root)]
    config.search = {"enable_indexing": False, "chroma_db_path": str(tmp_path / "vectors")}
    server = FileOpsServer("fs", AgentSystemConfig(), config)

    found = await server.call_with_status("fs_search_files", {"pattern": "**/*", "max_results": 500})
    walked = await server.call_with_status(
        "fs_list_directory", {"dir_path": str(root), "recursive": True, "max_results": 1000})

    assert found["engine"] == "python" and not found["truncated"] and not walked["truncated"]
    different = {}
    for name, folder in folders.items():
        def of(paths):
            return {p[len(folder) + 1:] for p in paths if p.startswith(folder + "/") and not p.endswith(".gitignore")}
        git = of(listed)
        assert git != set(_split(everything[name][1])), f"{name}: nothing is ignored"
        for how, result in (("search", found), ("listing", walked)):
            mine = of(Path(p).relative_to(root).as_posix() for p in result["files"])
            if mine != git:
                different[name, how] = {"only here": mine - git, "only git": git - mine}
    assert not different
