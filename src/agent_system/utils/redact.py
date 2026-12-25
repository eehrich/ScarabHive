"""Credentials out of what is shown or logged, told apart by their place, not by their value:

- everything below a field whose name says it holds one (``api_key``, ``clientSecret``, ``Authorization``); in a
  mapping called ``credentials``, which may be a reference, what only names one stays (``{"id": ..., "name": ...}``);
- in a list, what a command line gives an option, a variable or a header of such a name
  (``"--api-key", "sk-..."``, ``"SERVICE_TOKEN=..."``);
- in a URL, a parameter of such a name (``?key=...``) and the password (``redis://:pw@host``).
"""
from __future__ import annotations

import re
from typing import Any, Iterable

MASK = "***"

#: Where a name has a word boundary: ``accessToken``, ``X-API-Key`` and ``Access Token`` read as snake_case.
_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|[^A-Za-z0-9]+")
#: How the name of a credential's field ends. ``*_env`` names a variable (forge's ``token_env``), not its value,
#: and stays; so do counts like ``max_tokens``.
_SECRET_NAME = re.compile(
    r"(?:(?:^|_)(?:token|jwt|authorization|cookies?|credentials?|(?:secret|access|private|signing|encryption)_?key)"
    r"|(?:secret|password|passwd|passphrase|api_?key)s?)_?\d*$")
#: A field that may hold a credential or describe one, and what describes it there.
_CREDENTIALS_NAME = re.compile(r"(?:^|_)credentials?_?\d*$")
_DESCRIBES = frozenset({"id", "name", "type", "user", "username"})
#: Endings that mean a credential in an environment variable's name only: a ``sort_key`` or a ``first_pass`` is none.
_SECRET_VARIABLE = re.compile(r"[A-Z0-9_]*_(?:KEY|PASS|PWD|PAT)_?\d*")

#: A parameter of a URL's query or fragment. No nested quantifier: linear in the text.
_URL_PARAM = re.compile(r"([?&#]([\w.-]+)=)[^&#\s\"']+")
#: Names that mean a credential in a URL: elsewhere ``key`` is anything (``sorted(items, key=len)``).
_URL_SECRET = re.compile(r"(?:key|sig|pass|pwd|(?:[\w.-]*[_-])?signature)", re.IGNORECASE)
#: The password of a URL's userinfo (``scheme://user:password@host``); the user name stays. Up to the first @, whatever
#: is in between (many a client takes ``#``, ``?`` and ``/`` unencoded), and on to the last one before a slash. What a
#: slash follows at once is a port (``host:80/a@b``) or a drive. Not over a further ``://``: linear in the text.
_USERINFO_PASSWORD = re.compile(
    r"(://[^/@\s:\"'\[]*:)(?!\d+/|(?<=://\w:)/)(?:(?!://)[^\s\"'@])+(?:@[^/\s\"'@]*)*(?=@)")

#: A list's item that carries its name: ``--token=...``, ``SERVICE_TOKEN=...``, ``Authorization: ...``; the value may
#: have several lines.
_NAMED_ITEM = re.compile(r"(-{0,2}([\w.-]+)([=:]\s*))\S.*", re.DOTALL)
#: An option whose value is the next item. ``- Reset password`` is a line of a text.
_OPTION = re.compile(r"-{1,2}([A-Za-z][\w.-]*)")


def _snake_case(name: str) -> str:
    return _BOUNDARY.sub("_", name).lower()


def is_secret_name(name: Any) -> bool:
    """Whether a field called ``name`` holds a credential: the one list of such names."""
    return isinstance(name, str) and bool(
        _SECRET_NAME.search(_snake_case(name)) or _SECRET_VARIABLE.fullmatch(name))


def _masked_param(param: re.Match[str]) -> str:
    secret = is_secret_name(param[2]) or _URL_SECRET.fullmatch(param[2])
    return param[1] + MASK if secret else param[0]


def mask_url_credentials(text: str) -> str:
    """``text`` with the value of every credential parameter of a URL masked (``?key=***&alt=sse``),
    and the password in every URL's userinfo (``redis://:***@host``)."""
    return _URL_PARAM.sub(_masked_param, _USERINFO_PASSWORD.sub(rf"\1{MASK}", text))


def redact_secrets(value: Any) -> Any:
    """``value`` with every credential masked (see the module).

    Dicts, lists and tuples are copied; what cannot be a credential stays as it is: None, a bool, an empty
    value, and any other object -- a cancellation token among tool parameters is the very object."""
    return _redacted(value, False, False)


def _redacted(value: Any, secret: bool, described: bool) -> Any:
    """``secret``: a credential, whatever is in it. ``described``: below ``credentials``, where a field may describe it."""
    if isinstance(value, dict):
        return _redact_fields(value, secret, described)
    if isinstance(value, list):
        return _redact_items(value, secret, described)
    if isinstance(value, tuple):
        return tuple(_redact_items(value, secret, described))
    if (secret or described) and value and isinstance(value, (str, bytes, int, float)) and not isinstance(value, bool):
        return MASK
    return mask_url_credentials(value) if isinstance(value, str) else value


def _redact_fields(fields: dict[Any, Any], secret: bool, described: bool) -> dict[Any, Any]:
    shown = {}
    for key, item in fields.items():
        name = key if isinstance(key, str) else ""
        words = _snake_case(name)
        hidden, inside = secret or is_secret_name(name), described and words not in _DESCRIBES
        if isinstance(item, dict):
            if _CREDENTIALS_NAME.search(words):
                hidden, inside = secret, True
            elif words == "tokens" and not all(isinstance(count, (int, float)) for count in item.values()):
                hidden = True
        shown[key] = _redacted(item, hidden, inside)
    return shown


def _redact_items(items: Iterable[Any], secret: bool, described: bool) -> list[Any]:
    """The items of a list, read as a command line: an option's value is the item behind it or joined with ``=``,
    a header is ``Name: value`` behind ``-H``."""
    shown: list[Any] = []
    option = ""  # the name of the one in front, without its dashes
    for item in items:
        named = _NAMED_ITEM.fullmatch(item) if isinstance(item, str) else None
        if named and is_secret_name(named[2]) and (named[3][0] == "=" or option in ("H", "header")):
            shown.append(named[1] + MASK)
        else:
            shown.append(_redacted(item, secret or is_secret_name(option), described))
        match = _OPTION.fullmatch(item) if isinstance(item, str) else None
        option = match[1] if match else ""
    return shown
