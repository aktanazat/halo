"""Loopback Modbus TCP connector for the simulated liquid handler."""

from contextlib import contextmanager

from connectors.core import InstrumentHost


@contextmanager
def open_session(domain: str, *, trace=None):
    """Start an isolated endpoint and connect the pymodbus client."""
    if domain != "liquid_handler":
        raise ValueError(f"expected liquid_handler, got {domain!r}")
    from .client import ModbusSession
    from .server import serve

    host = InstrumentHost(domain)
    with serve(host) as port:
        session = ModbusSession(port, host.tool_specs(), trace=trace)
        try:
            yield session
        finally:
            session.close()
