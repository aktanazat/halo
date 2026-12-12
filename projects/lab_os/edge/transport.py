"""Line I/O for operator-selected pySerial and PyVISA endpoints."""

from contextlib import closing, contextmanager
from math import ceil
from typing import Protocol

import pyvisa
import serial

MAX_LINE = 512


class WireError(RuntimeError):
    """Do not retry: stream alignment or device state may be unknown."""


class Wire(Protocol):
    def write(self, command: str) -> None: ...
    def query(self, command: str) -> str: ...


class LineWire:
    def __init__(self, send, receive, terminator: str):
        self._send = send
        self._receive = receive
        self._end = terminator.encode("ascii")

    def write(self, command: str) -> None:
        data = command.encode("ascii") + self._end
        try:
            if self._send(data) != len(data):
                raise WireError("Short wire write")
        except (OSError, pyvisa.errors.VisaIOError) as exc:
            raise WireError("Wire write failed or timed out") from exc

    def query(self, command: str) -> str:
        self.write(command)
        try:
            data = self._receive()
            if len(data) > MAX_LINE or not data.endswith(self._end):
                raise WireError("Missing or oversized complete reply")
            body = data[:-len(self._end)].decode("ascii")
        except (OSError, UnicodeError, pyvisa.errors.VisaIOError) as exc:
            raise WireError("Wire reply malformed or timed out") from exc
        if not body or not body.isprintable():
            raise WireError("Empty or malformed wire reply")
        return body.strip()


@contextmanager
def serial_wire(port, terminator, *, baud=9600, framing="8N1", timeout=2.0):
    """Local serial port only, with hardware and software flow control disabled."""
    import os

    bits, parity, stop = framing
    with serial.Serial(
        port,
        baudrate=baud,
        bytesize=int(bits),
        parity=parity,
        stopbits=int(stop),
        timeout=timeout,
        write_timeout=timeout,
        exclusive=True if os.name == "posix" else None,
    ) as link:
        yield LineWire(
            link.write,
            lambda: link.read_until(terminator.encode("ascii"), size=MAX_LINE),
            terminator,
        )


@contextmanager
def visa_wire(address, terminator, *, timeout=2.0):
    """TCPIP INSTR/SOCKET using PyVISA-py, including the real loopback demo socket."""
    if not address.upper().startswith("TCPIP"):
        raise ValueError("Only TCPIP VISA resources are supported")
    with (
        closing(pyvisa.ResourceManager("@py")) as manager,
        manager.open_resource(address, open_timeout=ceil(timeout * 1000)) as link,
    ):
        link.timeout = ceil(timeout * 1000)
        link.read_termination = terminator

        def receive():
            # Ask VISA to stop on either a terminator/EOI or this fixed byte cap.
            data, _ = link.visalib.read(link.session, MAX_LINE)
            return data

        yield LineWire(link.write_raw, receive, terminator)
