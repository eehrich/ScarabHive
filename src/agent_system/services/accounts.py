"""What an admin does to the accounts: the rules behind both APIs for it, ``/admin/users`` and the Users panel, which
only put the refusals into their own words and status codes.

Create, change and the checks of the other two await nothing: an admin demoted or deactivated by another request
cannot get in between the route's check of who asks and the write.
"""
from __future__ import annotations

from agent_system.auth.database import UserDatabase
from agent_system.auth.models import User, UserCreate, UserInDB, UserRole, UserUpdate
from agent_system.services import user_data


class OwnAccount(Exception):
    """Refused for the account the admin is signed in with: so one active admin always stays."""


class NoSuchAccount(LookupError):
    pass


def create_account(db: UserDatabase, new: UserCreate) -> UserInDB:
    """ValueError for a name or address that is taken, a reserved name, or one that still holds a deleted account's
    data."""
    user_data.refuse_name_with_data(new.username)
    return db.create_user(new)


def change_account(db: UserDatabase, admin: User, user_id: int, update: UserUpdate,
                   login_generation: int) -> tuple[UserInDB, bool]:
    """The changed account, and whether the change ended the login that made it -- the admin's own new password -- so
    that the route renews it (``auth_endpoints.renew_own_login``).

    One's own password is written only while that login (of ``login_generation``) still holds: PasswordChangedMeanwhile
    otherwise. ValueError for an address that is taken.
    """
    own = user_id == admin.id
    if own and (update.role not in (None, UserRole.ADMIN) or update.is_active is False):
        raise OwnAccount
    ends_login = own and update.password is not None
    changed = db.update_user(user_id, update, expected_generation=login_generation if ends_login else None)
    if changed is None:
        raise NoSuchAccount(user_id)
    return changed, ends_login


async def delete_account(db: UserDatabase, admin: User, user_id: int) -> user_data.Removal:
    """The account and everything kept under it."""
    user = _another(db, admin, user_id)
    if not db.delete_user(user_id):
        raise NoSuchAccount(user_id)
    # after the account, so nobody signs in with it while its data goes
    return await user_data.remove_user_data(user.username)


async def remove_account_data(db: UserDatabase, admin: User, user_id: int) -> user_data.Removal:
    """Everything kept under the account; the account stays."""
    return await user_data.remove_user_data(_another(db, admin, user_id).username, account_stays=True)


def _another(db: UserDatabase, admin: User, user_id: int) -> UserInDB:
    if user_id == admin.id:
        raise OwnAccount
    user = db.get_user_by_id(user_id)
    if user is None:
        raise NoSuchAccount(user_id)
    return user
