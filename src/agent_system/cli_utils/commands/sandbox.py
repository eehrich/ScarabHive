"""``agent-cli sandbox``: set up, show and undo the optional Windows sandbox (utils/windows_sandbox.py)."""
from __future__ import annotations

import argparse
import getpass
import os
import sys

from ...config import load_settings
from ...paths import user_path
from ...utils import windows_sandbox as ws


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-cli sandbox", description="The optional Windows sandbox: the commands of a project's terminals "
        "run as a Windows account of their own, which reaches neither the other projects nor this installation's "
        "private files. setup and remove need an administrator's console.")
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("setup", help="set a project folder up, or bring it up to date")
    setup.add_argument("folder", help="the project: the folder its terminals work in")
    setup.add_argument("--write", action="append", default=[], metavar="FOLDER",
                       help="a further folder its commands may write (a terminal's writable_roots)")
    setup.add_argument("--read", action="append", default=[], metavar="FOLDER",
                       help="a folder its commands may read that Windows keeps to its user, e.g. a toolchain in a profile")
    setup.add_argument("--server-user", default=None, metavar="NAME",
                       help="the Windows user the ScarabHive server runs as (default: you)")
    setup.add_argument("--yes", action="store_true", help="do not ask")
    commands.add_parser("status", help="show what is set up")
    remove = commands.add_parser("remove", help="undo the setup of a project: account, groups and rights")
    remove.add_argument("folder", nargs="?", help="the project")
    remove.add_argument("--all", action="store_true", help="every project, and the sandbox with them")
    remove.add_argument("--yes", action="store_true", help="do not ask")
    return parser


def _user() -> str:
    return rf"{os.environ.get('USERDOMAIN') or '.'}\{getpass.getuser()}"


def _confirmed(yes: bool) -> bool:
    if not ws.is_administrator():
        print("\nNothing was changed: this needs an administrator's console (Run as administrator).", file=sys.stderr)
        return False
    if yes:
        return True
    try:
        return input("\nGo on? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _set_up(args: argparse.Namespace) -> int:
    folders = ws.checked_folders([str(user_path(folder)) for folder in (args.folder, *args.write)])
    reads = ws.checked_folders([str(user_path(folder)) for folder in args.read])
    state = ws.load_state()
    server = args.server_user or (state.server if state else _user())
    known = next((p for p in state.projects if os.path.normcase(p.root) == os.path.normcase(folders[0])), None
                 ) if state else None
    print(f"This {'brings up to date' if known else 'sets up'} the Windows sandbox for the project {folders[0]}:\n")
    if not known:
        print("  - a local account without administrator's rights that runs its commands, and a group that keeps the\n"
              "    other projects' accounts out")
    for folder in folders:
        print(f"  - rights for that account on {folder}: read and write, not its git directory unless a terminal may")
    for folder in reads:
        print(f"  - rights for that account on {folder}: read")
    for folder in (*known.writable, *known.readable) if known else ():
        if folder not in (*folders, *reads):
            print(f"  - no rights any more on {folder}, which this command does not name")
    for place, whole in ws.private_places().items():
        print(f"  - closed to the sandbox's accounts: {place}{'' if whole else ' (the files directly in it)'}")
    print(f"  - a Python of the sandbox's own, the passwords and a home folder in {ws.state_dir()}\n"
          f"  - the server runs as {server}")
    if state is None:
        print("\nFrom then on a terminal working in a folder that is not set up refuses its commands, unless its own\n"
              "sandbox mode or processes.sandbox says otherwise.")
    if state is not None and state.projects:
        print("\nRunning commands of the projects that are set up are ended.")
    print("\nOther rights stay as they are. Undo: agent-cli sandbox remove")
    if not _confirmed(args.yes):
        return 1
    ws.set_up(folders[0], folders[1:], reads, server, say=lambda line: print(f"  {line}", flush=True))
    print("\nDone. Restart ScarabHive: its terminals take it at their next start.")
    return 0


def _status() -> int:
    state = ws.load_state()
    if state is None:
        print("The Windows sandbox is not set up for this installation. It is optional; commands run as the server's "
              "user.")
        return 0
    print(f"Windows sandbox, server runs as {state.server}, state in {ws.state_dir()}")
    for project in state.projects:
        print(f"\n{project.root}\n  account {project.account}")
        for name, folders in (("write", project.writable), ("read", project.readable)):
            for folder in folders:
                print(f"  {name:5} {folder}")
    problems = ws.problems(state)
    for problem in problems:
        print(f"\nPROBLEM: {problem}")
    return 1 if problems else 0


def _remove(args: argparse.Namespace) -> int:
    if bool(args.folder) == args.all:
        print("Name one project folder, or --all.", file=sys.stderr)
        return 2
    print("Running commands of every project are ended.")
    print(f"This removes {'the whole Windows sandbox' if args.all else args.folder}: accounts, groups, their rights on "
          f"the folders and their home folders. The projects stay.")
    if not _confirmed(args.yes):
        return 1
    ws.remove(None if args.all else str(user_path(args.folder)), say=lambda line: print(f"  {line}", flush=True))
    print("\nDone. Restart ScarabHive.")
    return 0


def run_sandbox_command(argv: list[str], config_path: str | None = None) -> int:
    args = _parser().parse_args(argv)
    if os.name != "nt":
        print("agent-cli sandbox is for Windows. Linux confines with bubblewrap, without a setup.", file=sys.stderr)
        return 2
    try:
        if args.command != "remove":  # the private places the configuration moves elsewhere are the server's too
            load_settings(config_path)
        return {"setup": lambda: _set_up(args), "status": _status, "remove": lambda: _remove(args)}[args.command]()
    except (ws.SandboxSetupError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
