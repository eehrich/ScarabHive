"""What the install scripts start beside the API: wait until it answers, then say how to log in -- below the API's
own start-up lines, which push everything printed before them off the screen -- and open the browser.

    python scripts/when_it_answers.py URL START_COMMAND [--open]

Standard library only. Silent where the API does not come up: its own output says why. That is after three minutes, when
the API has ended, and where something answers at once -- the API needs seconds, so it is another one, still running.
"""
from __future__ import annotations

import http.client
import os
import sys
import time
import urllib.error
import urllib.request
import webbrowser

NOTE = """
================================================================================
  ScarabHive is running: {url}

  Log in with the admin account. While the chat has no API key, the Setup panel
  opens by itself and asks for it.

  Stop it here with Ctrl+C. Start it again with: {start}
================================================================================
"""


#: Never through a proxy: one that cannot reach this machine's loopback answers too, with its own error page.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def answers(url: str, tries: int = 180, pause: float = 1.0) -> bool:
    api = os.getppid()  # install.sh becomes the API by exec; on Windows this never changes, install.ps1 ends us instead
    for _ in range(tries):
        try:
            OPENER.open(url, timeout=2).close()
            return True
        except urllib.error.HTTPError:
            return True  # it answers, if only with a login
        except (OSError, http.client.HTTPException):
            if os.getppid() != api:
                return False
            time.sleep(pause)
    return False


def main(argv: list[str]) -> int:
    url, start, *options = argv
    if answers(url, tries=1) or not answers(url):
        return 0
    time.sleep(1)  # the last start-up lines, and the request above in the API's log
    print(NOTE.format(url=url, start=start), flush=True)
    if "--open" in options:
        webbrowser.open(url)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:  # Ctrl+C on the API reaches what shares its console
        pass
