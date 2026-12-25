"""A page of another site cannot act through the browser of someone who uses this server.

With auth on it would act as the account whose cookie the browser holds. The cookie is SameSite=Lax: another
*site*'s page gets it sent only with a top-level GET, but another *origin* of the same site (another port on this
host, a sibling subdomain) with every request, a form POST or a fetch included. With auth off no cookie is needed:
every request acts as the operator. Such a page could start runs, delete or post; it only cannot read the answers
(CORS).

How a request is judged, as Go's ``net/http`` CrossOriginProtection does:

- GET, HEAD and OPTIONS pass: they change nothing. The one GET that does, ``GET /events`` with a task, asks
  ``any_page_can_send`` itself.
- With a Bearer value it passes (then the cookie is not what authenticates, see ``dependencies._authenticate``),
  and with auth on also without the ``access_token`` cookie.
- An ``Origin`` in ``trusted`` (the credentialed CORS allowlist) passes.
- ``Sec-Fetch-Site``, which current browsers send to HTTPS and localhost addresses: ``same-origin`` and ``none``
  (the user's own navigation) pass, ``same-site`` and ``cross-site`` do not.
- Without it -- plain HTTP to another address, or an older browser -- ``Origin`` decides: its host and port must
  be the request's ``Host``, or the ``X-Forwarded-Host`` a proxy that rewrites ``Host`` sets (a page cannot set
  that header on a form or a no-cors fetch). ``Origin: null`` (a sandboxed frame, a file) fails, also when the
  request names no host. A plain-HTTP proxy that rewrites ``Host`` and sets no ``X-Forwarded-Host`` gets every
  write refused: it has to pass one of the two.
- Neither header: not a browser, or a same-origin request of a browser that sends neither. It passes.

With auth off the ``Host`` is judged too, for every method: a page whose name was rebound to this machine (DNS) is
of the server's own origin to the browser and reads the answers as well (``CrossSiteGuard._own_host``).
"""
from __future__ import annotations

import ipaddress
from fnmatch import fnmatchcase
from typing import Any, Iterable, Optional
from urllib.parse import urlsplit

from starlette.responses import JSONResponse

from agent_system.auth.credentials import access_token_cookie, bearer_credentials, first_headers

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
#: what a browser sends when the user navigated themselves, or the page is of this origin
OWN = frozenset({"same-origin", "none"})


def is_json(content_type: Optional[str]) -> bool:
    """Whether a body is declared as JSON. A page makes a browser send any text cross-site without asking first
    (a form, a ``no-cors`` fetch), only not with this type: a route that insists on it cannot be fed that way."""
    return (content_type or "").partition(";")[0].strip().lower() == "application/json"


def any_page_can_send(scope: dict[str, Any]) -> bool:
    """Whether a link or an image on any website makes a browser send this GET: the sign-in cookie authenticates
    it, or a browser says that it sent it (``Sec-Fetch-Mode``; with auth off that is all there is to see).

    ``Sec-Fetch-Site: none`` proves nothing here: a link opened from a mail program sends it too. ``Authorization``
    and ``X-API-Key`` a page cannot set across origins without asking first (CORS)."""
    headers = first_headers(scope)
    if bearer_credentials(headers) or headers.get(b"x-api-key"):
        return False
    return b"sec-fetch-mode" in headers or access_token_cookie(headers) is not None


def install(app: Any, auth: Any) -> None:
    """Origins the credentialed CORS allowlist names may send it too: ``auth.cors_origins`` with
    ``auth.cors_credentials`` while ``auth.enabled`` is on, as ``configure_cors`` grants it -- a ``*`` among them
    drops the credentials."""
    credentialed = auth.enabled and auth.cors_enabled and auth.cors_credentials and "*" not in auth.cors_origins
    trusted = auth.cors_origins if credentialed else ()
    app.add_middleware(CrossSiteGuard, trusted=trusted,
                       own_hosts=None if auth.enabled else auth.trusted_hosts or ())


class CrossSiteGuard:
    """``own_hosts``: None with auth on. With auth off every request is judged, not only one with the cookie, and
    these are the host names (or patterns such as ``*.example.com``) the server answers to besides its addresses."""

    def __init__(self, app: Any, trusted: Iterable[str] = (), own_hosts: Optional[Iterable[str]] = None) -> None:
        self.app = app
        self.trusted = frozenset(origin.rstrip("/").lower() for origin in trusted)  # a "*" matches no Origin
        self.own_hosts = None if own_hosts is None else tuple(name.lower() for name in own_hosts)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        refusal = self._refusal(scope) if scope["type"] == "http" else None
        if refusal is not None:
            status, detail = refusal
            await JSONResponse({"detail": detail}, status_code=status)(scope, receive, send)
            return
        await self.app(scope, receive, send)

    def _refusal(self, scope: dict[str, Any]) -> Optional[tuple[int, str]]:
        if self.own_hosts is not None and not self._own_host(scope):
            return 400, ("Unknown host name: with auth.enabled false this server answers to localhost and to IP "
                         "addresses. List any other name it is reached by in auth.trusted_hosts.")
        if scope.get("method") not in SAFE_METHODS and not self.allowed(scope):
            return 403, ("Cross-origin request refused: the browser says it does not come from this site's own pages "
                         "(behind a proxy: pass Host, or set X-Forwarded-Host).")
        return None

    def _own_host(self, scope: dict[str, Any]) -> bool:
        """Whether the Host is one no other page can have: DNS rebinds a name, not an address, and browsers resolve
        localhost themselves. A request without a Host comes from no browser."""
        server = scope.get("server")
        if not server or not _is_ip(str(server[0])):
            return True  # no network socket: a request of this process to itself (plugins/agent_tasks.py)
        header = first_headers(scope).get(b"host")
        if header is None:
            return True
        try:
            host = urlsplit(f"//{header}").hostname or ""
        except ValueError:  # e.g. "[::1"
            return False
        return (_is_ip(host) or host == "localhost" or host.endswith(".localhost")
                or any(fnmatchcase(host, name) for name in self.own_hosts or ()))

    def allowed(self, scope: dict[str, Any]) -> bool:
        headers = first_headers(scope)  # the first of a repeated header, as Starlette reads
        if bearer_credentials(headers):
            return True
        if self.own_hosts is None and not access_token_cookie(headers):
            return True
        origin = headers.get(b"origin", "").strip().rstrip("/").lower()
        if origin in self.trusted:
            return True
        site = headers.get(b"sec-fetch-site")
        if site is not None:
            return site.strip().lower() in OWN
        if not origin:
            return True
        netloc = urlsplit(origin).netloc  # empty for "null"
        hosts = {headers.get(name, "").split(",")[0].strip().lower() for name in (b"host", b"x-forwarded-host")}
        return bool(netloc) and netloc in hosts


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True
