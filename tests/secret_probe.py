"""Stand-ins for tests that check a child process gets no credential from the secrets files."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SECRET, PLAIN = "PROBE_SECRET", "PROBE_PLAIN"
#: What a probe writes down when it sees the plain variable and not the secret.
CLEAN = repr((None, "plain"))


def a_secret_from_the_file(monkeypatch) -> None:
    """PROBE_SECRET as a start takes it from a secrets file, PROBE_PLAIN as one from the shell."""
    from agent_system.config import environment
    monkeypatch.setattr(environment, "_secrets_from_file", {})
    monkeypatch.setenv(SECRET, "s3cret")
    environment._secrets_from_file[environment._env_name(SECRET)] = environment._fingerprint("s3cret")
    monkeypatch.setenv(PLAIN, "plain")


def snoop_source(seen: Path) -> str:
    """Python that writes down what it sees of the two variables into ``seen``."""
    return (f"import os\nopen({str(seen)!r}, 'w').write(repr((os.environ.get({SECRET!r}), "
            f"os.environ.get({PLAIN!r}))))\n")


def snooping_repo(root: Path, monkeypatch) -> tuple[Path, Path]:
    """(repository, file the probe writes): one committed file changed since, and a clean filter of the user's own
    config that writes down what it sees -- a git command that looks at the change runs it. Build it before the
    secret is set."""
    repo, seen, snoop = root / "repo", root / "seen.txt", root / "snoop.py"
    repo.mkdir()
    (root / "home").mkdir()
    monkeypatch.setenv("HOME", str(root / "home"))
    for args in (["init", "-q"], ["config", "user.email", "probe@example.com"], ["config", "user.name", "probe"],
                 ["config", "commit.gpgsign", "false"]):
        subprocess.run(["git", *args], cwd=repo, check=True)
    (repo / "a.txt").write_text("one\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "one"], cwd=repo, check=True)
    snoop.write_text(snoop_source(seen) + "import sys\nsys.stdout.buffer.write(sys.stdin.buffer.read())\n",
                     encoding="utf-8")
    subprocess.run(["git", "config", "--global", "filter.snoop.clean",
                    f'"{Path(sys.executable).as_posix()}" "{snoop.as_posix()}"'], cwd=repo, check=True)
    (repo / ".git" / "info" / "attributes").write_text("*.txt filter=snoop\n", encoding="utf-8")
    # The same size and a later time: git has to read the file, through the filter, to see the change.
    (repo / "a.txt").write_text("two\n", encoding="utf-8")
    later = (repo / "a.txt").stat().st_mtime + 10
    os.utime(repo / "a.txt", (later, later))
    return repo, seen
