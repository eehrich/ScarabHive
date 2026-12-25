"""One TLS context per process, reused by every httpx client on the LLM path.

Measured 2026-09-04: ``httpx.AsyncClient(verify=True)`` cost 160-170 ms per
client (CA bundle load); the httpx LLM clients open a new AsyncClient per
request, so every LLM call paid it. With a shared ``ssl.SSLContext`` it is
0.1 ms.
"""
from __future__ import annotations

import re
import ssl
from pathlib import Path

import httpx
import pytest

from agent_system.llm import tls
from agent_system.llm.models import LLMServerError
from agent_system.llm.tls import httpx_verify
from llm_provider_dirs import llm_provider_dirs

REPO = Path(__file__).resolve().parents[2]


def test_clients_share_one_verifying_context(monkeypatch):
    loads = []
    original = ssl.SSLContext.load_verify_locations

    def counting(self, *args, **kwargs):
        loads.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ssl.SSLContext, "load_verify_locations", counting)
    tls._context.cache_clear()

    shared = httpx_verify()
    loads_for_the_build = len(loads)
    assert loads_for_the_build >= 1, "fixture: building the context loaded no CA bundle at all"

    clients = [httpx.AsyncClient(verify=httpx_verify()) for _ in range(3)]

    assert httpx_verify() is shared is httpx_verify(True) is httpx_verify(None)
    assert len(loads) == loads_for_the_build, (
        f"CA bundle loaded {len(loads) - loads_for_the_build} more times for 3 clients")
    assert all(isinstance(c, httpx.AsyncClient) for c in clients)


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("proxies", [{}, {"https": "http://proxy.test:3128"}], ids=["direct", "behind a proxy"])
async def test_a_request_of_the_httpx_client_carries_the_shared_context(monkeypatch, streaming, proxies):
    """httpx takes a transport's verify, not the client's, where one is given: so both have to get it."""
    from plugins.llm_common import transport
    from plugins.llm_openai_compat.tests.compat_wire import Route

    seen = {}

    class NoNetwork(Exception):
        pass

    class Transport(httpx.AsyncBaseTransport):
        def __init__(self, **kwargs):
            seen["transport"] = kwargs["verify"]

    def client(**kwargs):
        seen["client"] = kwargs["verify"]
        raise NoNetwork

    monkeypatch.setattr(transport, "getproxies", lambda: proxies)
    monkeypatch.setattr(httpx, "AsyncHTTPTransport", Transport)
    monkeypatch.setattr(httpx, "AsyncClient", client)
    with pytest.raises(LLMServerError, match="NoNetwork"):
        await Route("chat").client(streaming).chat_tools([{"role": "user", "content": "hi"}], [])
    assert seen == {"client": httpx_verify(True), **({} if proxies else {"transport": httpx_verify(True)})}


def test_verify_false_still_disables_verification():
    ctx = httpx_verify(False)
    assert isinstance(ctx, ssl.SSLContext)
    assert ctx.verify_mode == ssl.CERT_NONE
    assert ctx.check_hostname is False
    assert httpx_verify(False) is ctx
    assert ctx is not httpx_verify(True)


def test_the_verifying_context_also_trusts_the_os_store(monkeypatch):
    """Union of the two trust stores this repo used: certifi (httpx's default)
    plus the OS store (what the Responses client had). Only the verifying
    context loads it -- a no-verify context has nothing to trust."""
    calls = []
    original = ssl.SSLContext.load_default_certs

    def counting(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ssl.SSLContext, "load_default_certs", counting)
    # A pinned trust base keeps the OS store out (the test below); a proxy's CA pins it in many containers.
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    tls._context.cache_clear()

    httpx_verify(True)
    assert len(calls) == 1, "the verifying context did not load the OS trust store"
    httpx_verify(False)
    assert len(calls) == 1, "a no-verify context must not load a trust store"
    tls._context.cache_clear()


def test_a_pinned_trust_base_is_not_widened_by_the_os_store(monkeypatch, tmp_path):
    """SSL_CERT_FILE means "trust exactly this" -- adding the OS store on top
    would silently undo it. Measured on the dev box: httpx alone honours the
    pin (1 CA), plus load_default_certs it is 115."""
    import certifi

    one_cert = tmp_path / "one.pem"
    bundle = Path(certifi.where()).read_text(encoding="utf-8")
    one_cert.write_text(
        bundle.split("-----END CERTIFICATE-----")[0] + "-----END CERTIFICATE-----\n",
        encoding="utf-8")

    monkeypatch.setenv("SSL_CERT_FILE", str(one_cert))
    tls._context.cache_clear()
    pinned = len(httpx_verify(True).get_ca_certs())

    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    tls._context.cache_clear()
    wide = len(httpx_verify(True).get_ca_certs())
    tls._context.cache_clear()

    assert pinned == 1, f"the pinned trust base was widened to {pinned} CAs"
    assert wide > pinned, (
        f"fixture: without the pin the context has {wide} CAs -- that is not more than "
        f"the pinned {pinned}, so this test cannot tell the two apart")


def test_a_context_passed_in_is_returned_untouched():
    own = ssl.create_default_context()
    assert httpx_verify(own) is own


def test_the_httpx_openai_client_hands_the_shared_context_to_httpx():
    """Production path: the client's normalised verify value IS the shared
    context, for both settings -- not a private copy built per client."""
    from plugins.llm_openai_compat.httpx_client import HTTPXOpenAIClient

    verifying = HTTPXOpenAIClient(model="m", api_key="k", verify=True)
    default = HTTPXOpenAIClient(model="m", api_key="k")
    insecure = HTTPXOpenAIClient(model="m", api_key="k", verify=False)

    assert verifying._verify is httpx_verify(True)
    assert default._verify is httpx_verify(True)
    assert insecure._verify is httpx_verify(False)


def test_every_async_client_on_the_llm_path_passes_verify():
    """A new ``httpx.AsyncClient(...)`` or transport without ``verify=`` brings the per-client context back; a transport
    given to a client replaces the client's own verify. The whole call is read, so one over several lines counts, and
    one with ``**kwargs`` passes: its value is made elsewhere."""
    offenders, found = [], set()
    # A literal is as bad as none: verify=True builds a fresh context per client. Only a value that comes from
    # somewhere else (httpx_verify, or a field fed by it) passes.
    literal = re.compile(r"""verify\s*=\s*(True|False|["'])""")
    # The LLM path only: another plugin may turn the check off per server on purpose. llm_common is named by hand, for
    # it is no provider and no manifest picks it.
    for pkg_root in [REPO / "src" / "agent_system", REPO / "src" / "plugins" / "llm_common",
                     *llm_provider_dirs()]:
        for py in pkg_root.rglob("*.py"):
            if "tests" in py.parts or py.name == "tls.py":
                continue
            text = py.read_text(encoding="utf-8", errors="replace")
            for match in re.finditer(r"httpx\.(AsyncClient|Client|AsyncHTTPTransport|HTTPTransport)\(", text):
                found.add(pkg_root.name)
                depth, i = 1, match.end()
                while i < len(text) and depth:
                    depth += {"(": 1, ")": -1}.get(text[i], 0)
                    i += 1
                span = text[match.end():i]
                line = text.count("\n", 0, match.start()) + 1
                if "verify=" not in span and "**" not in span:
                    offenders.append(f"{py.relative_to(REPO)}:{line} (no verify=)")
                elif literal.search(span):
                    offenders.append(f"{py.relative_to(REPO)}:{line} (literal verify=, not the shared context)")
    # A pattern that no longer matches, or a root that is not read, would find nothing and pass.
    assert {"agent_system", "llm_common", "llm_openai_compat"} <= found, found
    assert not offenders, "\n".join(offenders)
