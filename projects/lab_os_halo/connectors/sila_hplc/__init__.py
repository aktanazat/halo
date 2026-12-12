"""Simulated HPLC served over SiLA 2 and driven by the sila2 client library.

All instruments, data and replays are simulated. No real hardware was used.
"""

from .client import open_session

__all__ = ["open_session"]
