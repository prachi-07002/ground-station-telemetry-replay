"""Telemetry packet framing: sync header, sequence, timestamp, channels, CRC-16.

Wire format (big-endian, fixed size):
    sync 2s | seq I | packet_time d | 8 x float channels d | mode B | crc H
Channels: altitude_m, velocity_mps, attitude_deg, battery_v,
          motor_temp_c, avionics_temp_c, pressure_kpa, accel_mps2
CRC is CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over everything
before the CRC field. Known check value: crc16(b"123456789") == 0x29B1.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

SYNC = b"\x47\x53"  # "GS"
CHANNELS = (
    "altitude_m", "velocity_mps", "attitude_deg", "battery_v",
    "motor_temp_c", "avionics_temp_c", "pressure_kpa", "accel_mps2",
)
MODES = ("PAD", "ASCENT", "COAST", "DESCENT", "LANDED")
_BODY = struct.Struct(">2sId8dB")
PACKET_SIZE = _BODY.size + 2


def crc16(data: bytes, init: int = 0xFFFF) -> int:
    crc = init
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


@dataclass
class Packet:
    seq: int
    packet_time: float          # onboard clock (may drift vs ground truth)
    channels: dict[str, float]
    mode: str
    recv_time: float | None = None   # ground-station receive time, set on arrival

    def encode(self) -> bytes:
        body = _BODY.pack(
            SYNC, self.seq, self.packet_time,
            *[self.channels[name] for name in CHANNELS],
            MODES.index(self.mode),
        )
        return body + struct.pack(">H", crc16(body))


class PacketError(ValueError):
    pass


def decode(raw: bytes) -> Packet:
    """Validate sync, length and CRC; raise PacketError on any problem."""
    if len(raw) != PACKET_SIZE:
        raise PacketError(f"bad length {len(raw)} != {PACKET_SIZE}")
    body, crc_bytes = raw[:-2], raw[-2:]
    (expected,) = struct.unpack(">H", crc_bytes)
    if crc16(body) != expected:
        raise PacketError("CRC mismatch")
    sync, seq, packet_time, *rest = _BODY.unpack(body)
    if sync != SYNC:
        raise PacketError("bad sync header")
    values, mode_idx = rest[:8], rest[8]
    if mode_idx >= len(MODES):
        raise PacketError("bad mode byte")
    return Packet(seq=seq, packet_time=packet_time,
                  channels=dict(zip(CHANNELS, values)), mode=MODES[mode_idx])
