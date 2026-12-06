"""
Shared HTTP etiquette for the free public APIs we call (Nominatim,
Wikimedia, ...).

Why this lives in one place: Nominatim's usage policy allows at most 1
request/second *across everything we send them*. Before this module, the
search agent and the web-evidence agent each kept their own timer, so a
search followed immediately by a reverse lookup could exceed the limit.
One shared throttle makes the policy true no matter which agent calls.
"""

import threading
import time

import requests

# Identifies the app to the services we call. Wikimedia's User-Agent policy
# (https://meta.wikimedia.org/wiki/User-Agent_policy) asks for
# "<tool>/<version> (<contact>) <library>/<version>" and answers HTTP 429 to
# scripts without a way to contact the operator; Nominatim blocks generic
# agents. The contact is the project's public repository (agreed Dec 6).
USER_AGENT = (f"AccessMapAI/0.1 (https://github.com/DevAni27/AccessMap-AI; college project) "
              f"python-requests/{requests.__version__}")


class Throttle:
    """Blocks callers so that successive wait() returns are at least
    `min_interval` seconds apart. Thread-safe: FastAPI runs sync endpoints
    in a thread pool, so two requests can arrive at the same moment."""

    def __init__(self, min_interval: float):
        self._min_interval = min_interval
        self._lock = threading.Lock()
        self._last = float("-inf")  # time.monotonic() of the last release

    def wait(self) -> None:
        with self._lock:
            delay = self._last + self._min_interval - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._last = time.monotonic()


# Nominatim: max 1 request/second (https://operations.osmfoundation.org/policies/nominatim/)
nominatim_throttle = Throttle(1.0)