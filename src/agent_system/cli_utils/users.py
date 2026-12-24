"""
User Management CLI Commands

Provides command-line interface for user management operations.
"""

from __future__ import annotations

import getpass
from pathlib import Path
from typing import Optional
import logging

import typer
from pydantic import ValidationError
from tabulate import tabulate

from agent_system.cli_utils.common import colorize, supports_color

from agent_system.auth.database import setup_database, user_db_path, UserDatabase
from agent_system.auth.models import UserCreate, UserUpdate, UserRole, validation_reasons
from agent_system.config.settings import load_settings
from agent_system.services.user_data import refuse_name_with_data


# add_completion=False: the completion installer targets a program named after
# this module, not `agent-cli users`, and its options broke the `list` default.
app = typer.Typer(help="User management commands", add_completion=False,
                  context_settings={"help_option_names": ["-h", "--help"]})
logger = logging.getLogger(__name__)

#: The agent-cli --config path, set before the app runs. Without it the user
#: commands read the default config whatever --config said.
CONFIG_PATH: Optional[str] = None


_validation_message = validation_reasons


def get_configured_db() -> UserDatabase:
    """Get database instance from configuration."""
    try:
        config = load_settings(CONFIG_PATH)
        return setup_database(user_db_path(config.auth.database_path if config.auth else None))
    except typer.Exit:
        # Deliberate exits (cancel, not-found) must not be re-reported as errors
        raise
    except Exception as e:
        typer.echo(f"Error loading configuration: {e}", err=True)
        raise typer.Exit(1)


@app.command("list")
def list_users(
    limit: int = typer.Option(100, help="Maximum number of users to show"),
    skip: int = typer.Option(0, help="Number of users to skip"),
):
    """List all users."""
    try:
        db = get_configured_db()
        users = db.list_users(skip=skip, limit=limit)
        
        if not users:
            typer.echo("No users found.")
            return
        
        # Prepare colorful table data
        headers = ["ID", "USERNAME", "EMAIL", "FULL NAME", "ROLE", "ACTIVE", "CREATED"]
        rows = []
        
        for user in users:
            # Colorize role
            role_text = user.role.value.upper()
            if supports_color():
                if user.role == UserRole.ADMIN:
                    role_text = colorize(role_text, "35")  # Magenta for admin
                elif user.role == UserRole.USER:
                    role_text = colorize(role_text, "36")  # Cyan for user
                else:
                    role_text = colorize(role_text, "37")  # White for guest
            
            # Colorize active status
            active_text = "YES" if user.is_active else "NO"
            if supports_color():
                if user.is_active:
                    active_text = colorize(active_text, "32")  # Green for active
                else:
                    active_text = colorize(active_text, "31")  # Red for inactive
            
            rows.append([
                user.id,
                user.username,
                user.email,
                user.full_name or "-",
                role_text,
                active_text,
                user.created_at.strftime("%Y-%m-%d %H:%M") if user.created_at else "-"
            ])
        
        typer.echo(tabulate(rows, headers=headers, tablefmt="github"))
        typer.echo(f"\nTotal: {len(users)} users")
        
    except typer.Exit:
        # Deliberate exits (cancel, not-found) must not be re-reported as errors
        raise
    except Exception as e:
        typer.echo(f"Error listing users: {e}", err=True)
        raise typer.Exit(1)


@app.command("create")
def create_user(
    username: str = typer.Argument(..., help="Username"),
    email: str = typer.Argument(..., help="Email address"),
    password: Optional[str] = typer.Option(None, "--password", "-p", help="Password (will prompt if not provided)"),
    full_name: Optional[str] = typer.Option(None, "--name", "-n", help="Full name"),
    role: str = typer.Option("user", "--role", "-r", help="User role (user, admin, guest)"),
    admin: bool = typer.Option(False, "--admin", help="Make user an admin"),
    inactive: bool = typer.Option(False, "--inactive", help="Create user as inactive"),
):
    """Create a new user."""
    try:
        # Get password if not provided
        if not password:
            password = getpass.getpass("Password: ")
            password_confirm = getpass.getpass("Confirm password: ")
            if password != password_confirm:
                typer.echo("Passwords do not match!", err=True)
                raise typer.Exit(1)
        
        # Determine role
        if admin:
            user_role = UserRole.ADMIN
        else:
            try:
                user_role = UserRole(role.lower())
            except ValueError:
                typer.echo(f"Invalid role: {role}. Use 'user', 'admin', or 'guest'.", err=True)
                raise typer.Exit(1)
        
        # Create user
        db = get_configured_db()
        user_data = UserCreate(
            username=username,
            email=email,
            password=password,
            full_name=full_name,
            role=user_role,
            is_active=not inactive
        )
        
        refuse_name_with_data(user_data.username, archive_root=_archive_root())
        created_user = db.create_user(user_data)

        typer.echo("✓ User created successfully:")
        typer.echo(f"  ID: {created_user.id}")
        typer.echo(f"  Username: {created_user.username}")
        typer.echo(f"  Email: {created_user.email}")
        typer.echo(f"  Role: {created_user.role.value}")
        typer.echo(f"  Active: {'Yes' if created_user.is_active else 'No'}")

    except ValidationError as e:
        typer.echo(f"Error: {_validation_message(e)}", err=True)
        raise typer.Exit(1)
    except ValueError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)
    except typer.Exit:
        # Deliberate exits (cancel, not-found) must not be re-reported as errors
        raise
    except Exception as e:
        typer.echo(f"Error creating user: {e}", err=True)
        raise typer.Exit(1)


@app.command("delete")
def delete_user(
    username: str = typer.Argument(..., help="Username to delete"),
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation"),
):
    """Delete a user."""
    try:
        db = get_configured_db()
        
        # Get user
        user = db.get_user_by_username(username)
        if not user:
            typer.echo(f"User '{username}' not found.", err=True)
            raise typer.Exit(1)
        
        # Confirm deletion
        if not force:
            confirm = typer.confirm(f"Delete user '{username}' (ID: {user.id}) and all their sessions and data, for good?")
            if not confirm:
                typer.echo("Cancelled.")
                raise typer.Exit(0)
        
        # The account first, so nobody signs in with it while its data goes.
        if not db.delete_user(user.id):
            typer.echo(f"Failed to delete user '{username}'.", err=True)
            raise typer.Exit(1)
        typer.echo(f"✓ User '{username}' deleted successfully.")
        _remove_data(user.username)
        
    except typer.Exit:
        # Deliberate exits (cancel, not-found) must not be re-reported as errors
        raise
    except Exception as e:
        typer.echo(f"Error deleting user: {e}", err=True)
        raise typer.Exit(1)


def _archive_root() -> Optional[Path]:
    """The session archive the configuration names; None for the default beside the sessions."""
    archive = getattr(getattr(load_settings(CONFIG_PATH), "session_archive", None), "archive_path", None)
    return Path(archive) if archive else None


def _remove_data(username: str, *, account_stays: bool = False) -> None:
    """Remove what is kept under ``username`` and say what went (services/user_data.py)."""
    import asyncio
    from agent_system.services.user_data import remove_user_data

    removal = asyncio.run(remove_user_data(username, archive_root=_archive_root(), plugins_here=False,
                                           account_stays=account_stays))
    typer.echo(f"  {removal.summary()}.")
    typer.echo("  What plugins keep for the user is removed when the app next starts.")
    if removal.errors:
        for error in removal.errors:
            typer.echo(f"  Not removed: {error}", err=True)
        raise typer.Exit(1)


@app.command("purge")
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
    # in any case, as the folders are found: "purge bob" must not empty the active account Bob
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
    _remove_data(username, account_stays=True)


@app.command("update")
def update_user(
    username: str = typer.Argument(..., help="Username to update"),
    email: Optional[str] = typer.Option(None, "--email", "-e", help="New email address"),
    full_name: Optional[str] = typer.Option(None, "--name", "-n", help="New full name"),
    password: Optional[str] = typer.Option(None, "--password", "-p", help="New password"),
    role: Optional[str] = typer.Option(None, "--role", "-r", help="New role (user, admin, guest)"),
    activate: bool = typer.Option(False, "--activate", help="Activate user"),
    deactivate: bool = typer.Option(False, "--deactivate", help="Deactivate user"),
):
    """Update user information."""
    try:
        db = get_configured_db()
        
        # Get user
        user = db.get_user_by_username(username)
        if not user:
            typer.echo(f"User '{username}' not found.", err=True)
            raise typer.Exit(1)
        
        # Collect, then build once: assigning to a model skips its validation.
        fields = {}
        if email:
            fields["email"] = email
        if full_name:
            fields["full_name"] = full_name
        if password:
            fields["password"] = password
        if role:
            try:
                fields["role"] = UserRole(role.lower())
            except ValueError:
                typer.echo(f"Invalid role: {role}. Use 'user', 'admin', or 'guest'.", err=True)
                raise typer.Exit(1)
        if activate:
            fields["is_active"] = True
        elif deactivate:
            fields["is_active"] = False
        try:
            update_data = UserUpdate(**fields)
        except ValidationError as e:
            typer.echo(f"Error: {_validation_message(e)}", err=True)
            raise typer.Exit(1)
        
        # Update user
        updated_user = db.update_user(user.id, update_data)
        
        if updated_user:
            typer.echo(f"✓ User '{username}' updated successfully.")
            typer.echo(f"  Email: {updated_user.email}")
            typer.echo(f"  Full Name: {updated_user.full_name or '-'}")
            typer.echo(f"  Role: {updated_user.role.value}")
            typer.echo(f"  Active: {'Yes' if updated_user.is_active else 'No'}")
            if password:
                typer.echo("  Logins made with the old password have ended; its API key is revoked.")
        else:
            typer.echo(f"Failed to update user '{username}'.", err=True)
            raise typer.Exit(1)
        
    except typer.Exit:
        # Deliberate exits (cancel, not-found) must not be re-reported as errors
        raise
    except Exception as e:
        typer.echo(f"Error updating user: {e}", err=True)
        raise typer.Exit(1)


@app.command("info")
def user_info(
    username: str = typer.Argument(..., help="Username"),
):
    """Show detailed user information."""
    try:
        db = get_configured_db()
        user = db.get_user_by_username(username)
        
        if not user:
            typer.echo(f"User '{username}' not found.", err=True)
            raise typer.Exit(1)
        
        typer.echo(f"User Information: {username}")
        typer.echo(f"  ID: {user.id}")
        typer.echo(f"  Username: {user.username}")
        typer.echo(f"  Email: {user.email}")
        typer.echo(f"  Full Name: {user.full_name or '-'}")
        typer.echo(f"  Role: {user.role.value}")
        typer.echo(f"  Active: {'Yes' if user.is_active else 'No'}")
        typer.echo(f"  API Key: {'Set' if user.api_key else 'Not set'}")
        typer.echo(f"  Created: {user.created_at.strftime('%Y-%m-%d %H:%M:%S') if user.created_at else '-'}")
        typer.echo(f"  Updated: {user.updated_at.strftime('%Y-%m-%d %H:%M:%S') if user.updated_at else '-'}")
        typer.echo(f"  Last Login: {user.last_login.strftime('%Y-%m-%d %H:%M:%S') if user.last_login else 'Never'}")
        
    except typer.Exit:
        # Deliberate exits (cancel, not-found) must not be re-reported as errors
        raise
    except Exception as e:
        typer.echo(f"Error getting user info: {e}", err=True)
        raise typer.Exit(1)


@app.command("generate-api-key")
def generate_api_key(
    username: str = typer.Argument(..., help="Username"),
):
    """Generate a new API key for a user."""
    try:
        db = get_configured_db()
        user = db.get_user_by_username(username)
        
        if not user:
            typer.echo(f"User '{username}' not found.", err=True)
            raise typer.Exit(1)
        
        api_key = db.generate_user_api_key(user.id)
        
        if api_key:
            typer.echo(f"✓ API key generated for user '{username}':")
            typer.echo(f"\n  {api_key}\n")
            typer.echo("⚠️  Save this key securely. It will not be shown again!")
        else:
            typer.echo(f"Failed to generate API key for user '{username}'.", err=True)
            raise typer.Exit(1)
        
    except typer.Exit:
        # Deliberate exits (cancel, not-found) must not be re-reported as errors
        raise
    except Exception as e:
        typer.echo(f"Error generating API key: {e}", err=True)
        raise typer.Exit(1)


@app.command("revoke-api-key")
def revoke_api_key(
    username: str = typer.Argument(..., help="Username"),
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation"),
):
    """Revoke a user's API key."""
    try:
        db = get_configured_db()
        user = db.get_user_by_username(username)
        
        if not user:
            typer.echo(f"User '{username}' not found.", err=True)
            raise typer.Exit(1)
        
        if not user.api_key:
            typer.echo(f"User '{username}' does not have an API key.", err=True)
            raise typer.Exit(1)
        
        # Confirm revocation
        if not force:
            confirm = typer.confirm(f"Revoke API key for user '{username}'?")
            if not confirm:
                typer.echo("Cancelled.")
                raise typer.Exit(0)
        
        if db.revoke_user_api_key(user.id):
            typer.echo(f"✓ API key revoked for user '{username}'.")
        else:
            typer.echo(f"Failed to revoke API key for user '{username}'.", err=True)
            raise typer.Exit(1)
        
    except typer.Exit:
        # Deliberate exits (cancel, not-found) must not be re-reported as errors
        raise
    except Exception as e:
        typer.echo(f"Error revoking API key: {e}", err=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
