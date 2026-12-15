"""The policy server <-> robot bridge protocol: one message = 4-byte big-endian length + an ``.npz`` (no pickle).

Plain numpy, so the robot (no torch, ROS 2 Humble's Python) and the server share it: the bridge copies this file
next to itself.
"""

import io
import socket
import struct

import numpy as np


def send(sock: socket.socket, **arrays) -> None:
    buf = io.BytesIO()
    np.savez(buf, **{k: np.asarray(v) for k, v in arrays.items()})
    data = buf.getvalue()
    sock.sendall(struct.pack(">I", len(data)) + data)


def _read(sock: socket.socket, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        chunk = sock.recv(n - len(out))
        if not chunk:
            raise ConnectionError("connection closed")
        out += chunk
    return bytes(out)


def recv(sock: socket.socket) -> dict:
    (n,) = struct.unpack(">I", _read(sock, 4))
    with np.load(io.BytesIO(_read(sock, n)), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
