"""The accounts, their preferences and token generations, in one SQLite file (``auth.database_path``)."""

from __future__ import annotations

import os
import sqlite3
import weakref
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, List
from contextlib import contextmanager
import logging

from pydantic import ValidationError

from agent_system.auth.models import TokenData, UserInDB, UserCreate, UserUpdate, UserRole, UserPreferences
from agent_system.auth.security import get_password_hash, generate_api_key, hash_api_key
from agent_system.paths import data_path, resolve_data_path


logger = logging.getLogger(__name__)


#: Whose the records are while authentication is off: one user, the owner (request_user.user_of).
LOCAL_USER = "local"


class PasswordChangedMeanwhile(Exception):
    """An expected_generation no longer holds: another password change came in between."""


# The compare in a compare-and-set: the account's generation is still the one the caller checked (none counts 0)
_SAME_GENERATION = "COALESCE((SELECT generation FROM token_generations WHERE user_id = ?), 0) = ?"


def _refuse_unless_gone(conn: sqlite3.Connection, user_id: int) -> None:
    """A compare-and-set that wrote nothing: the password changed meanwhile, unless the account is gone."""
    if conn.execute("SELECT 1 FROM users WHERE id = ?", (user_id,)).fetchone() is not None:
        raise PasswordChangedMeanwhile(f"The password of user ID {user_id} changed meanwhile")


def user_db_path(db_path: Optional[str | Path] = None) -> Path:
    """Where the user store of ``db_path`` (``auth.database_path``) is: a ``data/...`` value -- the
    configuration's own default among them -- in the data directory, nothing given ``users.db`` there.

    UserDatabase opens this; a reader that must not create the store (agent_access) asks it too, so
    both read the same file.
    """
    return resolve_data_path(db_path) if db_path else data_path("users.db")


def _duplicate_message(error: sqlite3.IntegrityError, user: UserCreate) -> str:
    """The ValueError text of an insert a UNIQUE constraint refused: which of the two was taken."""
    if "email" in str(error):
        return f"Email '{user.email}' already exists"
    return f"Username '{user.username}' already exists"


class UserDatabase:
    """The user store; each call opens a connection of its own, so any thread may use it."""

    #: An account with its token generation (without a row it counts 0), in one statement: read in two, a password
    #: change in between pairs the old password with the new count.
    _ACCOUNTS = ("SELECT u.*, COALESCE(g.generation, 0) AS generation FROM users u"
                 " LEFT JOIN token_generations g ON g.user_id = u.id")

    def __init__(self, db_path: Optional[Path] = None):
        """Opens the file ``user_db_path(db_path)`` and creates it, or what it lacks."""
        self.db_path = user_db_path(db_path)
        self._canonical_path = Path(os.path.realpath(self.db_path))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._use_wal()

    def _use_wal(self) -> None:
        """Write-ahead log: a request that looks an account up does not wait for whoever writes.

        A disk without shared memory (some network and container mounts) cannot do it, and another process that has
        the file open refuses the switch: the store works all the same, a lookup then waits for a writer.
        """
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        # Kept open: the last connection to close removes the -wal and -shm files, and making them anew costs a
        # request more than its lookup.
        weakref.finalize(self, conn.close)
        try:
            mode = conn.execute("PRAGMA journal_mode = WAL").fetchall()[0][0]
            conn.execute("SELECT 1 FROM users LIMIT 1").fetchall()  # opens both files
        except sqlite3.Error as exc:
            mode = f"{type(exc).__name__}: {exc}"
        if mode != "wal":
            conn.close()
            logger.warning("User database %s runs without a write-ahead log (%s): a request waits while another "
                           "process writes to it", self.db_path, mode)

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    full_name TEXT,
                    hashed_password TEXT NOT NULL,
                    api_key TEXT UNIQUE,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    role TEXT NOT NULL DEFAULT 'user',
                    created_at TEXT NOT NULL,
                    updated_at TEXT,
                    last_login TEXT
                )
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_username ON users(username)
            """)
            # The column's UNIQUE compares case; a name is one name in any case. create_user checks and inserts in
            # two statements: of "Alice" and "alice" registered at once, this index refuses the second.
            self._index_in_any_case(cursor, "username", "usernames")
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_email ON users(email)
            """)
            # An address is one in any case too: the sign-in and the reset link find the account by it.
            self._index_in_any_case(cursor, "email", "email addresses")
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_api_key ON users(api_key)
            """)
            # A table of its own rather than a column of `users`: an existing database gets it without a migration.
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS user_preferences (
                    user_id INTEGER PRIMARY KEY,
                    data TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            # How often the account's password was changed: a token carries the count it was issued under (`gen`),
            # and one issued before a change signs nobody in. An account without a row counts 0.
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS token_generations (
                    user_id INTEGER PRIMARY KEY,
                    generation INTEGER NOT NULL
                )
            """)
            conn.commit()
            logger.info(f"User database initialized at {self.db_path}")
    
    def _index_in_any_case(self, cursor: sqlite3.Cursor, column: str, what: str) -> None:
        """``idx_<column>_nocase``. A store that does not get it works all the same."""
        try:
            cursor.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS idx_{column}_nocase ON users({column} COLLATE NOCASE)")
            return
        except sqlite3.IntegrityError:
            reason = f"it holds {what} that differ only in case; they stay"
        except sqlite3.OperationalError as exc:  # a file or disk that cannot be written, a writer that does not end
            reason = str(exc)
        logger.warning("User database %s has no index over its %s in any case (%s): whether a new one is taken is "
                       "checked before it is written, not by the database", self.db_path, what, reason)

    @contextmanager
    def _get_connection(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()
    
    #: Names of what runs without an account: "cli_user" in agent-cli and agent-run (--session-user), "anonymous"
    #: on the web, LOCAL_USER in the records. An account under one would share its sessions and pass every check
    #: made by name.
    RESERVED_USERNAMES = frozenset({"cli_user", "anonymous", LOCAL_USER})

    def create_user(self, user: UserCreate) -> UserInDB:
        """The new account; ValueError for a reserved name, or a name or address that is taken."""
        if user.username.casefold() in self.RESERVED_USERNAMES:
            raise ValueError(f"Username '{user.username}' is reserved")
        # In any case: a user's sessions live in a directory named after them, and on Windows "Admin" and "admin"
        # are one.
        with self._get_connection() as conn:
            taken = conn.execute("SELECT 1 FROM users WHERE username = ? COLLATE NOCASE",
                                 (user.username,)).fetchone()
        if taken:
            raise ValueError(f"Username '{user.username}' already exists")
        if self.get_user_by_email(user.email):
            raise ValueError(f"Email '{user.email}' already exists")
        
        hashed_password = get_password_hash(user.password)
        created_at = datetime.now(timezone.utc).isoformat()
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute("""
                    INSERT INTO users (
                        username, email, full_name, hashed_password,
                        is_active, role, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    user.username,
                    user.email,
                    user.full_name,
                    hashed_password,
                    user.is_active,
                    user.role.value,
                    created_at
                ))
            except sqlite3.IntegrityError as exc:
                # Taken between the checks above and this insert (another registration at once)
                raise ValueError(_duplicate_message(exc, user)) from exc
            conn.commit()
            user_id = cursor.lastrowid
        
        logger.info(f"Created user: {user.username} (ID: {user_id})")
        return self.get_user_by_id(user_id)  # type: ignore
    
    def _one(self, where: str, *values: Any) -> Optional[UserInDB]:
        with self._get_connection() as conn:
            row = conn.execute(f"{self._ACCOUNTS} WHERE {where} LIMIT 1", values).fetchone()
        return self._row_to_user(row) if row else None

    def get_user_by_id(self, user_id: int) -> Optional[UserInDB]:
        """Get user by ID."""
        return self._one("u.id = ?", user_id)

    def get_user_by_username(self, username: str) -> Optional[UserInDB]:
        """Get user by username."""
        return self._one("u.username = ?", username)

    def get_user_in_any_case(self, username: str) -> Optional[UserInDB]:
        """The account that holds this name, written in whatever case -- one name is one account (create_user)."""
        return self._one("u.username = ? COLLATE NOCASE", username)

    def get_user_by_email(self, email: str) -> Optional[UserInDB]:
        """The account with this address, written in whatever case. An older store may hold two that differ only in
        case: then the one spelt exactly so."""
        # As typed too: NOCASE folds A-Z only. IN, not OR: SQLite drops the collation of "x = ? OR x = ? COLLATE NOCASE"
        return self._one("u.email COLLATE NOCASE IN (?, ?) ORDER BY u.email = ? DESC, u.id",
                         email, email.lower(), email)

    def get_user_by_api_key(self, api_key_hash: str) -> Optional[UserInDB]:
        """Get user by hashed API key."""
        return self._one("u.api_key = ?", api_key_hash)

    def account_of_token(self, token: TokenData) -> Optional[UserInDB]:
        """The account a verified token signs in, active or not; None when it signs in nobody any more.

        The id binds the token to the account: a later one under a deleted user's name does not inherit its tokens.
        The generation binds it to the password: a change ends the logins made before.
        """
        user = self.get_user_by_username(token.username) if token.username else None
        if user is None or user.id != token.user_id or user.generation != token.generation:
            return None
        return user

    def list_users(self, skip: int = 0, limit: int = 100) -> List[UserInDB]:
        """List all users with pagination."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"{self._ACCOUNTS} ORDER BY u.created_at DESC LIMIT ? OFFSET ?",
                (limit, skip)
            )
            rows = cursor.fetchall()
            return [self._row_to_user(row) for row in rows]
    
    def count_users(self) -> int:
        """Total number of users (for pagination metadata)."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM users")
            return int(cursor.fetchone()[0])

    def update_user(self, user_id: int, update: UserUpdate,
                    expected_generation: Optional[int] = None) -> Optional[UserInDB]:
        """The account with the fields of ``update`` that are not None written; None if there is no such account.

        ``expected_generation``: the token generation under which the caller checked the password this update replaces.
        Another password change since refuses it (PasswordChangedMeanwhile): an admin's reset is not overwritten by the
        account whose logins it was meant to end. ValueError for an address that is taken.
        """
        user = self.get_user_by_id(user_id)
        if not user:
            return None
        
        updates = {}
        if update.email is not None:
            owner = self.get_user_by_email(update.email)
            if owner and owner.id != user_id:
                raise ValueError(f"Email '{update.email}' already exists")
            updates["email"] = update.email
        if update.full_name is not None:
            updates["full_name"] = update.full_name
        if update.is_active is not None:
            updates["is_active"] = update.is_active
        if update.role is not None:
            updates["role"] = update.role.value
        if update.password is not None:
            updates["hashed_password"] = get_password_hash(update.password)
            # An API key is a login too: one made with the old password -- by whoever knew it -- ends with it
            updates["api_key"] = None
        
        if not updates:
            return user
        
        updates["updated_at"] = datetime.now(timezone.utc).isoformat()
        
        set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
        where, params = "id = ?", [user_id]
        if expected_generation is not None:  # compare and set, in the statement that writes
            where += f" AND {_SAME_GENERATION}"
            params += [user_id, expected_generation]
        values = list(updates.values()) + params

        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    f"UPDATE users SET {set_clause} WHERE {where}",
                    values
                )
            except sqlite3.IntegrityError as exc:  # taken since the check above: the address is the one unique value here
                raise ValueError(f"Email '{update.email}' already exists") from exc
            if expected_generation is not None and cursor.rowcount == 0:  # nothing written, nothing committed
                _refuse_unless_gone(conn, user_id)
                return None  # deleted meanwhile: as if it had been gone when looked up
            if "hashed_password" in updates:  # the logins made with the old one end here
                cursor.execute("""
                    INSERT INTO token_generations (user_id, generation) VALUES (?, 1)
                    ON CONFLICT(user_id) DO UPDATE SET generation = generation + 1
                """, (user_id,))
            conn.commit()

        logger.info(f"Updated user ID {user_id}")
        return self.get_user_by_id(user_id)
    
    def delete_user(self, user_id: int) -> bool:
        """Deletes the account's rows, not the person's data (services/user_data.py); False if there is none."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM users WHERE id = ?", (user_id,))
            deleted = cursor.rowcount > 0  # read before the next statement resets it
            cursor.execute("DELETE FROM user_preferences WHERE user_id = ?", (user_id,))
            cursor.execute("DELETE FROM token_generations WHERE user_id = ?", (user_id,))
            conn.commit()
        
        if deleted:
            logger.info(f"Deleted user ID {user_id}")
        return deleted
    
    def get_preferences(self, user_id: int) -> UserPreferences:
        """A user's preferences, every key filled in; the defaults where they chose nothing."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT data FROM user_preferences WHERE user_id = ?", (user_id,)
            ).fetchone()
        if row is None:
            return UserPreferences()
        try:
            return UserPreferences.model_validate_json(row["data"])
        except ValidationError as e:
            # A stored choice this code no longer knows; refusing it would take the whole chat's display with it.
            logger.warning("Stored preferences of user ID %s no longer fit, using the defaults: %s",
                           user_id, e)
            return UserPreferences()

    def set_preferences(self, user_id: int, preferences: UserPreferences) -> UserPreferences:
        """Replace a user's preferences with `preferences`."""
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO user_preferences (user_id, data, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET data = excluded.data, updated_at = excluded.updated_at
                """,
                (user_id, preferences.model_dump_json(), datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
        return preferences

    def update_last_login(self, user_id: int) -> None:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE users SET last_login = ? WHERE id = ?",
                (datetime.now(timezone.utc).isoformat(), user_id)
            )
            conn.commit()
    
    def generate_user_api_key(self, user_id: int, expected_generation: Optional[int] = None) -> Optional[str]:
        """A new API key for the account, in plain text: only its hash is stored. None if there is no such account.

        ``expected_generation``: the token generation of the login that asks for the key; a password change since ended
        that login and refuses it (PasswordChangedMeanwhile).
        """
        user = self.get_user_by_id(user_id)
        if not user:
            return None
        
        api_key = generate_api_key()
        api_key_hash = hash_api_key(api_key)
        where, params = "id = ?", [user_id]
        if expected_generation is not None:  # compare and set, as update_user
            where += f" AND {_SAME_GENERATION}"
            params += [user_id, expected_generation]
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"UPDATE users SET api_key = ?, updated_at = ? WHERE {where}",
                [api_key_hash, datetime.now(timezone.utc).isoformat(), *params]
            )
            if expected_generation is not None and cursor.rowcount == 0:
                _refuse_unless_gone(conn, user_id)
                return None
            conn.commit()
        
        logger.info(f"Generated API key for user ID {user_id}")
        return api_key
    
    def revoke_user_api_key(self, user_id: int) -> bool:
        """Revoke a user's API key; False when there is none."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE users SET api_key = NULL, updated_at = ? WHERE id = ? AND api_key IS NOT NULL",
                (datetime.now(timezone.utc).isoformat(), user_id)
            )
            conn.commit()
            revoked = cursor.rowcount > 0
        
        if revoked:
            logger.info(f"Revoked API key for user ID {user_id}")
        return revoked
    
    def _row_to_user(self, row: sqlite3.Row) -> UserInDB:
        return UserInDB(
            id=row["id"],
            username=row["username"],
            email=row["email"],
            full_name=row["full_name"],
            hashed_password=row["hashed_password"],
            api_key=row["api_key"],
            is_active=bool(row["is_active"]),
            role=UserRole(row["role"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]) if row["updated_at"] else None,
            last_login=datetime.fromisoformat(row["last_login"]) if row["last_login"] else None,
            generation=row["generation"],
        )


# Global database instance (initialized in setup_database)
_db: Optional[UserDatabase] = None


def get_db() -> UserDatabase:
    """The store of this process; opened at the default path if setup_database named none."""
    global _db
    if _db is None:
        _db = UserDatabase()
    return _db


def setup_database(db_path: Optional[Path] = None) -> UserDatabase:
    """Opens the store ``get_db`` answers with from now on."""
    global _db
    _db = UserDatabase(db_path)
    return _db
