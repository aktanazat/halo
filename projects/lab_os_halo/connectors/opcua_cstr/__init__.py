"""Loopback OPC UA connector for the simulated CSTR."""

from contextlib import contextmanager


@contextmanager
def open_session(domain: str, *, trace=None):
    """Start an isolated endpoint and connect the asyncua client."""
    if domain != "cstr":
        raise ValueError(f"expected cstr, got {domain!r}")
    from .client import OpcUaSession
    from .server import CstrServer

    server = CstrServer()
    try:
        server.start()
        session = OpcUaSession(server.endpoint, server.host.tool_specs(), trace=trace)
        try:
            yield session
        finally:
            session.close()
    finally:
        server.stop()
