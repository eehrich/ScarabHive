"""`agent-cli users`: the accounts, straight from the user database, as a Typer app. The commands' docstrings are their
help."""

from __future__ import annotations

import getpass
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, NoReturn, Optional

import typer
from pydantic import ValidationError

from agent_system.auth.database import setup_database, user_db_path, UserDatabase
from agent_system.auth.models import UserCreate, UserInDB, UserUpdate, UserRole, validation_reasons
from agent_system.cli_utils.agent_runner import exit_if_reader_left
from agent_system.cli_utils.commands.table import print_table
from agent_system.cli_utils.common import colorize, local_time, stream_supports_unicode, supports_color
from agent_system.config.settings import load_settings
from agent_system.services.user_data import Removal, refuse_name_with_data
from agent_system.utils.text import fit_to_width, printable


# add_completion=False: the completion installer aims at a program named after this module, and its options would take
# the place of the `list` that is run without a command.
app = typer.Typer(help="User management commands", add_completion=False,
                  context_settings={"help_option_names": ["-h", "--help"]})

#: agent-cli's --config path, set before the app runs; None for the default.
CONFIG_PATH: Optional[str] = None


#: Columns a full name may take in the table: stored ones have any length.
_NAME_WIDTH = 40
_ROLE_COLOURS = {UserRole.ADMIN: "35", UserRole.USER: "36", UserRole.GUEST: "90"}


def _echo(message: str = "", *, err: bool = False) -> None:
    """Echo *message* while honouring agent-cli's --color / FORCE_COLOR mode (click strips ANSI into pipes)."""
    stream = sys.stderr if err else sys.stdout
    typer.echo(message, err=err, color=supports_color(stream))


def _ok_mark() -> str:
    glyph = "✓" if stream_supports_unicode(sample="✓") else "+"
    return colorize(glyph, "32")


def _warn_mark() -> str:
    glyph = "⚠️" if stream_supports_unicode(sample="⚠️") else "!"
    return colorize(glyph, "33")


def _fail(message: str, code: int = 1) -> NoReturn:
    typer.echo(message, err=True)
    raise typer.Exit(code)


@contextmanager
def _reported(doing: str) -> Iterator[None]:
    """Whatever fails while ``doing`` as one line and exit 1. A cancelled question and the command's own exits
    pass; a reader of stdout that left is no failure (agent_runner)."""
    try:
        yield
    except (typer.Exit, typer.Abort):
        raise
    except ValidationError as e:
        _fail(f"Error {doing}: {validation_reasons(e)}")
    except Exception as e:
        exit_if_reader_left(e)
        _fail(f"Error {doing}: {e}")


def get_configured_db() -> UserDatabase:
    """The user database the configuration names."""
    with _reported("loading configuration"):
        config = load_settings(CONFIG_PATH)
        return setup_database(user_db_path(config.auth.database_path if config.auth else None))


def _user_or_exit(db: UserDatabase, username: str) -> UserInDB:
    user = db.get_user_by_username(username)
    if user is None:
        _fail(f"User '{username}' not found.")
    return user


def _echo_user(user: UserInDB, *labels: str) -> None:
    """The named lines of an account, all of them without a name."""
    with_seconds = "%Y-%m-%d %H:%M:%S"
    lines: dict[str, Any] = {
        "ID": user.id,
        "Username": user.username,
        "Email": user.email,
        "Full Name": printable(user.full_name or "") or "-",
        "Role": user.role.value,
        "Active": "Yes" if user.is_active else "No",
        "API Key": "Set" if user.api_key else "Not set",
        "Created": local_time(user.created_at, with_seconds) or "-",
        "Updated": local_time(user.updated_at, with_seconds) or "-",
        "Last Login": local_time(user.last_login, with_seconds) or "Never",
    }
    for label in labels or lines:
        _echo(f"  {colorize(label + ':', '90')} {lines[label]}")


def _role(name: str) -> UserRole:
    try:
        return UserRole(name.lower())
    except ValueError:
        _fail(f"Invalid role: {name}. Use 'user', 'admin', or 'guest'.")


def _new_password() -> str:
    """The password of a new account: asked for twice, or the first line of a pipe -- getpass would read the
    console all the same on Windows, and wait for ever where there is none."""
    if not sys.stdin.isatty():
        password = sys.stdin.buffer.readline().decode("utf-8-sig").rstrip("\r\n")
        return password or _fail("No password: use --password, or send it on standard input.")
    password = getpass.getpass("Password: ")
    if password != getpass.getpass("Confirm password: "):
        _fail("Passwords do not match!")
    return password


@app.command("list")
@_reported("listing users")
def list_users(
    limit: int = typer.Option(100, help="Maximum number of users to show"),
    skip: int = typer.Option(0, help="Number of users to skip"),
):
    """List all users."""
    db = get_configured_db()
    users = db.list_users(skip=skip, limit=limit)
    if not users:
        typer.echo("No users found.")
        return
    print_table(
        [[
            user.id,
            user.username,
            user.email,
            fit_to_width(printable(user.full_name or ""), _NAME_WIDTH) or "-",
            colorize(user.role.value.upper(), _ROLE_COLOURS[user.role]),
            colorize("YES", "32") if user.is_active else colorize("NO", "31"),
            local_time(user.created_at) or "-",
        ] for user in users],
        ["ID", "USERNAME", "EMAIL", "FULL NAME", "ROLE", "ACTIVE", "CREATED"])
    typer.echo(f"\nShown: {len(users)} of {db.count_users()} users")


@app.command("create")
@_reported("creating user")
def create_user(
    username: str = typer.Argument(..., help="Username"),
    email: str = typer.Argument(..., help="Email address"),
    password: Optional[str] = typer.Option(
        None, "--password", "-p", help="Password; without it asked for, or read from standard input (one line)"),
    full_name: Optional[str] = typer.Option(None, "--name", "-n", help="Full name"),
    role: Optional[str] = typer.Option(None, "--role", "-r", help="User role (user, admin, guest; default: user)"),
    admin: bool = typer.Option(False, "--admin", help="Make user an admin"),
    inactive: bool = typer.Option(False, "--inactive", help="Create user as inactive"),
):
    """Create a new user."""
    user_role = _role(role) if role is not None else UserRole.ADMIN if admin else UserRole.USER
    if admin and user_role is not UserRole.ADMIN:
        _fail(f"--admin and --role {role} contradict each other.", code=2)
    user_data = UserCreate(
        username=username,
        email=email,
        password=_new_password() if password is None else password,
        full_name=full_name,
        role=user_role,
        is_active=not inactive,
    )
    db = get_configured_db()
    refuse_name_with_data(user_data.username, archive_root=_archive_root())
    created_user = db.create_user(user_data)
    _echo(f"{_ok_mark()} User created successfully:")
    _echo_user(created_user, "ID", "Username", "Email", "Role", "Active")


@app.command("delete")
@_reported("deleting user")
def delete_user(
    username: str = typer.Argument(..., help="Username to delete"),
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation"),
):
    """Delete a user."""
    db = get_configured_db()
    user = _user_or_exit(db, username)
    if not force and not typer.confirm(
            f"Delete user '{username}' (ID: {user.id}) and all their sessions and data, for good?"):
        typer.echo("Cancelled.")
        return
    # The account first, so nobody signs in with it while its data goes.
    if not db.delete_user(user.id):
        _fail(f"Failed to delete user '{username}'.")
    try:   # before the first line, which fails when stdout's reader left
        removal = _remove_data(user.username)
    finally:
        _echo(f"{_ok_mark()} User '{username}' deleted successfully.")
    _report(removal)


def _archive_root() -> Optional[Path]:
    """The session archive the configuration names; None for the default beside the sessions."""
    archive = getattr(getattr(load_settings(CONFIG_PATH), "session_archive", None), "archive_path", None)
    return Path(archive) if archive else None


def _remove_data(username: str, *, account_stays: bool = False) -> Removal:
    """Remove what is kept under ``username`` (services/user_data.py)."""
    import asyncio
    from agent_system.services.user_data import remove_user_data

    return asyncio.run(remove_user_data(username, archive_root=_archive_root(), plugins_here=False,
                                        account_stays=account_stays))


def _report(removal: Removal) -> None:
    """Say what went, and end with 1 when something could not be removed."""
    typer.echo(f"  {removal.summary()}.")
    typer.echo("  What plugins keep for the user is removed when the app next starts.")
    if removal.errors:
        for error in removal.errors:
            typer.echo(f"  Not removed: {error}", err=True)
        raise typer.Exit(1)


@app.command("purge")
@_reported("removing the data")
def purge_user_data(
    username: str = typer.Argument(..., help="Name of a deleted account, or of a deactivated one to keep"),
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation"),
):
    """Remove the data kept under a name: sessions, backups, archive, handed-over files, plugin data.

    For a deleted account's leftovers, or for a deactivated account that stays (someone left, the
    account is kept for the record). An active account is refused: its user may be working in the app,
    whose runs this command cannot stop -- deactivate it first, or use the Users panel.
    """
    from agent_system.services.user_data import user_data_left

    db = get_configured_db()
    # In any case, as the folders are found: "purge bob" must not empty the active account Bob.
    account = db.get_user_in_any_case(username)
    if account is not None:
        username = account.username
    if account is not None and account.is_active:
        typer.echo(f"'{username}' is an active account: deactivate it first "
                   f"('agent-cli users update {username} --deactivate'), or remove its data in the Users panel.",
                   err=True)
        raise typer.Exit(1)
    left = user_data_left(username, archive_root=_archive_root())
    if not left:
        typer.echo(f"Nothing is kept under '{username}'.")
        raise typer.Exit(0)
    if account is None:
        # as the deleted account wrote it: plugins compare the name exactly
        username = next((path.name for path in left if path.is_dir()), username)
    if not force:
        typer.echo("Kept under that name:")
        for path in left:
            typer.echo(f"  {path}")
        question = ("Remove it all for good? The account stays." if account is not None
                    else "Remove it all for good?")
        if not typer.confirm(question):
            typer.echo("Cancelled.")
            raise typer.Exit(0)
    # Also without an account: the name can be used on (--session-user), and what comes next is not this removal's.
    _report(_remove_data(username, account_stays=True))


@app.command("update")
@_reported("updating user")
def update_user(
    username: str = typer.Argument(..., help="Username to update"),
    email: Optional[str] = typer.Option(None, "--email", "-e", help="New email address"),
    full_name: Optional[str] = typer.Option(None, "--name", "-n", help="New full name (\"\" removes it)"),
    password: Optional[str] = typer.Option(None, "--password", "-p", help="New password"),
    role: Optional[str] = typer.Option(None, "--role", "-r", help="New role (user, admin, guest)"),
    activate: bool = typer.Option(False, "--activate", help="Activate user"),
    deactivate: bool = typer.Option(False, "--deactivate", help="Deactivate user"),
):
    """Update user information."""
    if activate and deactivate:
        _fail("--activate and --deactivate contradict each other.", code=2)
    given: dict[str, Any] = {
        "email": email,
        "full_name": full_name,
        "password": password,
        "role": _role(role) if role is not None else None,
        "is_active": True if activate else False if deactivate else None,
    }
    given = {name: value for name, value in given.items() if value is not None}
    if not given:
        _fail("Nothing to update: name at least one of --email, --name, --password, --role, --activate, "
              "--deactivate.", code=2)
    db = get_configured_db()
    user = _user_or_exit(db, username)
    # Built once from all of them: assigning to a model skips its validation.
    updated_user = db.update_user(user.id, UserUpdate(**given))
    if not updated_user:
        _fail(f"Failed to update user '{username}'.")
    _echo(f"{_ok_mark()} User '{username}' updated successfully.")
    _echo_user(updated_user, "Email", "Full Name", "Role", "Active")
    if password is not None:
        typer.echo("  Logins made with the old password have ended; its API key is revoked.")


@app.command("info")
@_reported("getting user info")
def user_info(
    username: str = typer.Argument(..., help="Username"),
):
    """Show detailed user information."""
    user = _user_or_exit(get_configured_db(), username)
    _echo(colorize(f"User Information: {username}", "1;36"))
    _echo_user(user)


@app.command("generate-api-key")
@_reported("generating API key")
def generate_api_key(
    username: str = typer.Argument(..., help="Username"),
):
    """Generate a new API key for a user."""
    db = get_configured_db()
    api_key = db.generate_user_api_key(_user_or_exit(db, username).id)
    if not api_key:
        _fail(f"Failed to generate API key for user '{username}'.")
    _echo(f"{_ok_mark()} API key generated for user '{username}':")
    _echo(f"\n  {colorize(api_key, '1;36')}\n")
    _echo(f"{_warn_mark()}  {colorize('Save this key securely. It will not be shown again!', '33')}")


@app.command("revoke-api-key")
@_reported("revoking API key")
def revoke_api_key(
    username: str = typer.Argument(..., help="Username"),
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation"),
):
    """Revoke a user's API key."""
    db = get_configured_db()
    user = _user_or_exit(db, username)
    if not user.api_key:
        _fail(f"User '{username}' does not have an API key.")
    if not force and not typer.confirm(f"Revoke API key for user '{username}'?"):
        typer.echo("Cancelled.")
        return
    if not db.revoke_user_api_key(user.id):
        _fail(f"Failed to revoke API key for user '{username}'.")
    _echo(f"{_ok_mark()} API key revoked for user '{username}'.")
