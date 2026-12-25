"""The accounts as data: what a request may set, what the store holds, what a client sees."""

from __future__ import annotations

import re
from datetime import datetime
from enum import Enum
from typing import Annotated, Literal, Optional
from pydantic import AfterValidator, BaseModel, EmailStr, Field, ConfigDict, ValidationError
from pydantic_core import PydanticCustomError

PASSWORD_MAX_BYTES = 72  # bcrypt refuses longer passwords

#: What an account name may be made of: what creating and registering one accepts, and so what a
#: stored account has (UserInDB validates every row it is read from). The middleware holds a token's
#: name and an account row against the same pattern (USERNAME_RE.fullmatch).
USERNAME_PATTERN = "^[a-zA-Z0-9_-]+$"
USERNAME_RE = re.compile(USERNAME_PATTERN)


def validation_reasons(error: ValidationError) -> str:
    """Field and reason per error, never the input: pydantic's own text echoes it, a password among it."""
    return "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())


def _check_password_bytes(password: str) -> str:
    if len(password.encode("utf-8")) > PASSWORD_MAX_BYTES:
        raise PydanticCustomError("password_too_long", f"The password is longer than {PASSWORD_MAX_BYTES} bytes")
    return password


Password = Annotated[str, Field(min_length=8), AfterValidator(_check_password_bytes)]
#: An address as it is stored and looked for: in lower case, since nobody types theirs the same way every time.
#: Not in UserBase: an older store holds addresses as typed, and those accounts are read as they are stored.
Email = Annotated[EmailStr, AfterValidator(str.lower)]
#: Checked where a name is given, not in UserBase: an account whose name is longer must stay readable.
FullName = Annotated[str, Field(max_length=200)]


class UserRole(str, Enum):
    """What an account may do; ranked in enforcement.ROLE_HIERARCHY."""
    ADMIN = "admin"
    USER = "user"
    GUEST = "guest"


class UserBase(BaseModel):
    """Base user schema with common fields."""
    username: str = Field(..., min_length=3, max_length=50, pattern=USERNAME_PATTERN)
    email: EmailStr
    full_name: Optional[str] = None
    is_active: bool = True
    role: UserRole = UserRole.USER


class UserCreate(UserBase):
    """Schema for user creation with password."""
    model_config = {"extra": "forbid"}

    email: Email
    full_name: Optional[FullName] = None
    password: Password


class UserRegister(BaseModel):
    """Self-registration (POST /auth/register, reachable without login).

    No role and no active flag: the server decides both (auth.registration:
    the default role, active at once or held for an admin's approval).
    Sending either is rejected, so nobody registers themselves as admin.
    """
    model_config = {"extra": "forbid"}

    username: str = Field(..., min_length=3, max_length=50, pattern=USERNAME_PATTERN)
    email: Email
    full_name: Optional[FullName] = None
    password: Password


class UserUpdate(BaseModel):
    """What an admin may change on an account; a field it does not know is refused, not ignored: ``active: false``
    answered with 200 reads as an account that is blocked."""
    model_config = {"extra": "forbid"}

    email: Optional[Email] = None
    full_name: Optional[FullName] = None
    is_active: Optional[bool] = None
    role: Optional[UserRole] = None
    password: Optional[Password] = None


class UserSelfUpdate(BaseModel):
    """What a user may change on their own account (PATCH /auth/me).

    Role and active state are an admin's decision: sending them is rejected,
    not ignored, so a client never believes it changed them. A new password
    or a new email needs the current one, checked on the server.
    """
    model_config = {"extra": "forbid"}

    email: Optional[Email] = None
    full_name: Optional[FullName] = None
    password: Optional[Password] = None
    current_password: Optional[str] = None


class ChatPreferences(BaseModel):
    """How the web chat shows a run (Settings -> Chat)."""
    model_config = {"extra": "forbid"}

    # When a run's step sections fold away: once it has answered, as soon as the next
    # step starts, or never.
    fold_steps: Literal["at_end", "at_next_step", "never"] = "at_end"
    # Whether a step's thinking is shown folded.
    thinking: Literal["collapsed", "expanded"] = "collapsed"
    # Whether a sub-agent's run, shown inside the call that started it, starts open.
    sub_agents: Literal["expanded", "collapsed"] = "expanded"
    # Whether a sub-agent's answer, inside its run, is shown folded. Folded by default: several of them
    # streaming at once keep the chat moving under the reader.
    sub_agent_output: Literal["collapsed", "expanded"] = "collapsed"
    # Whether a tool line shows its request id. Hidden by default: it says nothing to whoever
    # is not debugging, and a sub-agent's call's id fills half the line. Hidden, the time of
    # the line still names it on hover and copies it on a click.
    request_ids: Literal["hidden", "shown"] = "hidden"


class PanelPreferences(BaseModel):
    """Where the web shell opens a panel (Settings -> Panels)."""
    model_config = {"extra": "forbid"}

    # Beside the chat in the dock, or as a window of its own. A panel opened from another one opens where that one
    # is, and the layout restored on a visit keeps each where it was.
    open_as: Literal["docked", "window"] = "docked"


class UserPreferences(BaseModel):
    """What a user chose about how things are shown, kept with their account.

    Unknown keys are rejected rather than stored: a client that sends a name nobody
    reads would believe it changed something.
    """
    model_config = {"extra": "forbid"}

    chat: ChatPreferences = Field(default_factory=ChatPreferences)
    panels: PanelPreferences = Field(default_factory=PanelPreferences)


class User(UserBase):
    """User schema returned to clients (no sensitive data)."""
    id: int
    created_at: datetime
    updated_at: Optional[datetime] = None
    last_login: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class UserInDB(User):
    """User schema with hashed password (internal use only)."""
    hashed_password: str
    api_key: Optional[str] = None
    #: How often the password was changed: what a token of this account must carry (``gen``) to sign in.
    generation: int = 0


def public_user(user_in_db: User) -> User:
    """The User a client may see of an account row: every User field, no secrets.

    Built field by field: ``User.model_validate`` of a UserInDB returns that
    same UserInDB (pydantic does not revalidate an instance of a subclass),
    password hash and API key included.
    """
    return User(
        id=user_in_db.id,
        username=user_in_db.username,
        email=user_in_db.email,
        full_name=user_in_db.full_name,
        is_active=user_in_db.is_active,
        role=user_in_db.role,
        created_at=user_in_db.created_at,
        updated_at=user_in_db.updated_at,
        last_login=user_in_db.last_login,
    )


class Token(BaseModel):
    """JWT token response schema."""
    access_token: str
    refresh_token: Optional[str] = None
    token_type: str = "bearer"  # noqa: S105 -- a name or marker, not a secret
    expires_in: int  # seconds


class TokenData(BaseModel):
    """Token payload data."""
    username: Optional[str] = None
    user_id: Optional[int] = None
    role: Optional[UserRole] = None
    token_type: Optional[str] = "access"  # "access" or "refresh"  # noqa: S105 -- a name or marker, not a secret
    generation: int = 0  # the account's password changes when issued (UserInDB.generation)


class LoginRequest(BaseModel):
    """Login request schema."""
    username: str
    password: str


class RefreshTokenRequest(BaseModel):
    """Refresh token request schema."""
    refresh_token: str


class PasswordResetRequest(BaseModel):
    """Password reset request schema."""
    # As typed: of two accounts an older store holds under one address in different case, the one spelt so is meant.
    email: EmailStr


class PasswordReset(BaseModel):
    """Password reset schema with token."""
    token: str
    new_password: Password


class APIKeyResponse(BaseModel):
    """API key response schema."""
    api_key: str
    created_at: datetime
    note: str = "Save this key securely. It will not be shown again."
