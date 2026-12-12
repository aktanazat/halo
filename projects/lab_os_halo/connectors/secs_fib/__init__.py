"""SECS/GEM connector (secsgem) for the FIB-SEM simulator.

All instruments, data and replays are simulated. No real hardware was used.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from connectors.secs_fib.client import SecsSession
from connectors.secs_fib.server import DOMAIN, EquipmentProcess


@contextmanager
def open_session(domain: str = DOMAIN) -> Iterator[SecsSession]:
    """Start the equipment process, connect a GEM host and yield the session."""
    if domain != DOMAIN:
        raise ValueError(f"this connector serves {DOMAIN}")
    equipment = EquipmentProcess()
    try:
        session = SecsSession(equipment.port)
        try:
            yield session
        finally:
            session.close()
    finally:
        equipment.stop()
