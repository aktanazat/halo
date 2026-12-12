"""Loopback-only line bridge to the existing Lab OS simulator, never used for real devices."""

import socket
import socketserver
import threading
import time
from contextlib import contextmanager

from lab_os.drivers.sim_devices import Device

from .transport import MAX_LINE


class Handler(socketserver.StreamRequestHandler):
    def read_frame(self, ending):
        if ending != b"\r":
            return self.rfile.readline(MAX_LINE)
        frame = bytearray()
        while len(frame) < MAX_LINE and (byte := self.rfile.read(1)):
            frame += byte
            if byte == ending:
                break
        return frame

    def handle(self):
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        dev = self.server.device
        ending = dev.terminator.encode("ascii")
        last = time.monotonic()
        while raw := self.read_frame(ending):
            if not raw.endswith(ending):
                return
            try:
                line = raw.decode("ascii")
            except UnicodeError:
                return
            now = time.monotonic()
            dev.wait(now - last)
            last = now
            head = line.strip().split(" ", 1)[0]
            if head.endswith("?") or head == "S":
                self.wfile.write(dev.query(line).encode("ascii") + ending)
            else:
                dev.write(line)


@contextmanager
def listening(device: Device):
    # Non-threaded handler: exactly one client can operate this device at a time.
    with socketserver.TCPServer(("127.0.0.1", 0), Handler) as server:
        server.device = device
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        worker.start()
        try:
            yield f"TCPIP0::127.0.0.1::{server.server_address[1]}::SOCKET"
        finally:
            server.shutdown()
            worker.join()
