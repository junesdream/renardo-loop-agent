"""Is the SuperCollider server (scsynth) running? One OSC /status request over UDP.

Renardo talks to its own scsynth server: by default a custom server on the port in the Renardo
setting sc_backend.PORT (57000), or SuperCollider's default server on 57110 when
sc_backend.USE_DEFAULT_SERVER is on (renardo/sc_backend/templates/Renardo.sc.j2). scsynth
answers /status with /status.reply to the sender, so one small UDP round trip tells whether it
runs. No extra dependency: the OSC message is encoded here (address + empty type tag string,
each padded to a multiple of 4 bytes).
"""

from __future__ import annotations

import logging
import socket

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
RENARDO_DEFAULT_PORT = 57000  # sc_backend.PORT default
SUPERCOLLIDER_DEFAULT_PORT = 57110  # sc_backend.USE_DEFAULT_SERVER = true
TIMEOUT_S = 0.5
STATUS_REPLY = b"/status.reply"
SERVER_NOT_RUNNING = "SuperCollider server is not running – run Renardo.start; in SuperCollider and try again."


def _osc_string(text: str) -> bytes:
    """OSC string: ASCII, null-terminated, padded with nulls to a multiple of 4 bytes."""
    data = text.encode("ascii") + b"\0"
    return data + b"\0" * (-len(data) % 4)


def osc_message(address: str) -> bytes:
    """An OSC message without arguments, e.g. /status."""
    return _osc_string(address) + _osc_string(",")


def server_port() -> int:
    """The scsynth port Renardo uses, from its settings; the Renardo default if unreadable."""
    try:
        from renardo.settings_manager import settings

        if settings.get("sc_backend.USE_DEFAULT_SERVER"):
            return SUPERCOLLIDER_DEFAULT_PORT
        return int(settings.get("sc_backend.PORT") or RENARDO_DEFAULT_PORT)
    except Exception:  # renardo missing or settings unreadable: use the documented default
        logger.debug("Could not read the Renardo server port", exc_info=True)
        return RENARDO_DEFAULT_PORT


def server_running(host: str = HOST, port: int | None = None, timeout: float = TIMEOUT_S) -> bool:
    """True if scsynth answers an OSC /status request within `timeout` seconds."""
    target = (host, port if port is not None else server_port())
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(timeout)
            sock.sendto(osc_message("/status"), target)
            data, _ = sock.recvfrom(1024)
    except OSError:  # Timeout (no server) or connection refused
        return False
    return data.startswith(STATUS_REPLY)
