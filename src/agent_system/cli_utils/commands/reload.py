"""`agent-cli reload`: tell the running server to re-read its config -- one ``POST /admin/reload-config`` (admin key
required) and the report of what it refreshed. Nothing of the system starts here."""
from __future__ import annotations

import json
import os
import sys
from typing import Any

from ..common import colorize
from ..event_loop import run_async


def run_reload_command(args: Any, config: Any) -> None:
    """Post the reload and print the server's report; exit 1 when it failed."""
    try:
        import httpx
        from ...llm.tls import httpx_verify, network_ssl_verify
    except ImportError:
        print(json.dumps({"error": "httpx library not installed",
                          "message": "Install with: pip install httpx"}, indent=2))
        sys.exit(1)

    base_url = (args.reload_url or os.environ.get("AGENT_SERVER_URL")
                or "http://127.0.0.1:8000").rstrip("/")
    api_key = (args.reload_api_key or os.environ.get("AGENT_ADMIN_API_KEY")
               or os.environ.get("AGENT_API_KEY"))
    timeout = args.timeout if args.timeout is not None else (
        config.network.cli_request_timeout if config and config.network else 30.0)
    url = f"{base_url}/admin/reload-config"
    headers = {"X-API-Key": api_key} if api_key else {}

    async def _do_reload():
        async with httpx.AsyncClient(timeout=timeout, verify=httpx_verify(network_ssl_verify(config))) as client:
            return await client.post(url, headers=headers)

    try:
        resp = run_async(_do_reload())
    except httpx.ConnectError:
        print(json.dumps({"error": "cannot connect to server", "url": url,
                          "hint": "is the server running? set --url / AGENT_SERVER_URL"}, indent=2))
        sys.exit(1)
    except Exception as e:
        print(json.dumps({"error": str(e) or type(e).__name__, "url": url}, indent=2))
        sys.exit(1)

    if resp.status_code in (401, 403):
        print(json.dumps({"error": f"auth failed (HTTP {resp.status_code})",
                          "hint": "pass --api-key or set AGENT_ADMIN_API_KEY to an admin user's API key "
                                  "(a password change revokes it: generate a new one)"}, indent=2))
        sys.exit(1)
    if resp.status_code != 200:
        print(json.dumps({"error": f"server returned HTTP {resp.status_code}",
                          "body": resp.text[:500]}, indent=2))
        sys.exit(1)

    try:
        data = resp.json()
        report = data["report"]
        if not isinstance(report, dict):
            raise TypeError("the report is no object")
    except (ValueError, KeyError, TypeError):
        print(json.dumps({"error": "the answer is no reload report -- not a ScarabHive server?", "url": url,
                          "body": resp.text[:500]}, indent=2))
        sys.exit(1)
    # One server that failed to refresh makes the reload a failure, in both formats.
    failed = bool(report.get("errors"))
    if args.out_format == "json":
        print(json.dumps(data, indent=2, ensure_ascii=False))
        if failed:
            sys.exit(1)
        return

    refreshed = report.get("refreshed", [])
    print(f"\n{colorize('Config reload:', '1;36')}")
    if not refreshed:
        print(colorize("  No live server changed (already up to date, or the change needs a restart).", "90"))
    for item in refreshed:
        changes = item.get("changes", {})
        print(f"  {colorize('[ok]', '32')} {colorize(str(item.get('server')), '1')}: {', '.join(sorted(changes.keys()))}")
        for field, ch in changes.items():
            diff = f"{ch['old']!r} -> {ch['new']!r}" if "new" in ch else "changed"
            print(f"       {colorize(field + ':', '90')} {diff}")
    unsupported = report.get("unsupported", [])
    if unsupported:
        print(colorize(f"  ({len(unsupported)} server(s) without hot-reload support -- a new/changed "
                       f"definition there needs a restart)", "90"))
    waiting = (["auth"] if report.get("auth") else []) + report.get("restart", []) + [
        f"server {name}: no longer in the config" for name in report.get("not_in_config", [])]
    if waiting:
        print(colorize("  Takes effect on a restart:", "33"))
        for what in waiting:
            print(f"    {what}")
    for err in report.get("errors", []):
        print(f"  {colorize('[ERR]', '31')} {err.get('server')}: {colorize(str(err.get('error')), '31')}")
    if failed:
        sys.exit(1)
