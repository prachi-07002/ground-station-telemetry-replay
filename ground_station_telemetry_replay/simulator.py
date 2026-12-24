"""Simulated rocket flight + noisy sensors + impaired downlink.

This is a simulation only: an analytic altitude profile, synthetic sensor
noise, injected sensor faults (with ground-truth intervals for scoring),
and a downlink that loses, corrupts, duplicates, reorders and delays
packets, with onboard clock drift and one long downlink gap.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .packets import Packet

DT = 0.1               # 10 Hz telemetry
T_END = 60.0
LIFTOFF_T, APOGEE_T, LANDING_T = 2.0, 35.0, 58.0
APOGEE_M = 1200.0


def _ease(u: float) -> float:
    return (1.0 - math.cos(math.pi * u)) / 2.0


def _ease_deriv(u: float) -> float:
    return math.pi * math.sin(math.pi * u) / 2.0


def truth(t: float) -> tuple[float, float, str]:
    """(altitude_m, velocity_mps, mode) from the analytic profile."""
    if t < LIFTOFF_T:
        return 0.0, 0.0, "PAD"
    if t < APOGEE_T:
        u = (t - LIFTOFF_T) / (APOGEE_T - LIFTOFF_T)
        alt = APOGEE_M * _ease(u)
        vel = APOGEE_M * _ease_deriv(u) / (APOGEE_T - LIFTOFF_T)
        return alt, vel, "ASCENT" if u < 0.45 else "COAST"
    if t < LANDING_T:
        v = (t - APOGEE_T) / (LANDING_T - APOGEE_T)
        alt = APOGEE_M * (1.0 - _ease(v))
        vel = -APOGEE_M * _ease_deriv(v) / (LANDING_T - APOGEE_T)
        return alt, vel, "DESCENT"
    return 0.0, 0.0, "LANDED"


@dataclass
class Fault:
    name: str
    channel: str
    start: float
    end: float


@dataclass
class Downlink:
    """Raw packets as they arrive at the ground station, plus ground truth."""
    arrivals: list[tuple[float, bytes]] = field(default_factory=list)  # (recv_time, raw)
    sent: int = 0
    faults: list[Fault] = field(default_factory=list)
    clock_drift_ppm: float = 0.0
    gap: tuple[float, float] = (0.0, 0.0)


def simulate(seed: int = 42, packet_loss: float = 0.04, corrupt_rate: float = 0.01,
             duplicate_rate: float = 0.01, reorder_window: int = 5,
             clock_drift_ppm: float = 800.0, gap: tuple[float, float] = (44.0, 46.5),
             inject_faults: bool = True) -> Downlink:
    rng = random.Random(seed)
    n = int(T_END / DT) + 1
    faults = [
        Fault("altitude_bias", "altitude_m", 15.0, 18.0),
        Fault("battery_sag", "battery_v", 20.0, 23.0),
        Fault("motor_overtemp", "motor_temp_c", 40.0, 45.0),
    ] if inject_faults else []
    link = Downlink(sent=n, faults=faults, clock_drift_ppm=clock_drift_ppm, gap=gap)
    drift = clock_drift_ppm * 1e-6
    raw_packets: list[tuple[float, bytes]] = []

    for seq in range(n):
        t = seq * DT
        alt, vel, mode = truth(t)
        channels = {
            "altitude_m": alt + rng.gauss(0, 0.6),
            "velocity_mps": vel + rng.gauss(0, 0.25),
            "attitude_deg": 4.0 * math.sin(0.5 * t) + rng.gauss(0, 0.3),
            "battery_v": 16.8 - 0.018 * t + rng.gauss(0, 0.03),
            "motor_temp_c": 25.0 + 55.0 * (1 - math.exp(-max(t - LIFTOFF_T, 0) / 18.0))
                            + rng.gauss(0, 0.5),
            "avionics_temp_c": 24.0 + 0.12 * t + rng.gauss(0, 0.3),
            "pressure_kpa": 101.325 * math.exp(-alt / 8500.0) + rng.gauss(0, 0.05),
            "accel_mps2": rng.gauss(0, 0.4) + (18.0 if LIFTOFF_T <= t < 8 else 0.0),
        }
        if inject_faults:
            if 15.0 <= t <= 18.0:
                channels["altitude_m"] += 25.0        # step bias: cross-channel check
            if 20.0 <= t <= 23.0:
                channels["battery_v"] -= 2.2          # sag below threshold
            if 40.0 <= t <= 45.0:
                channels["motor_temp_c"] += 9.0 * (t - 40.0)  # ramp to +45 C

        packet = Packet(seq=seq, packet_time=t * (1.0 + drift) + 0.05,
                        channels=channels, mode=mode)
        raw = bytearray(packet.encode())
        if gap[0] <= t <= gap[1]:
            continue                                   # long downlink gap
        if rng.random() < packet_loss:
            continue                                   # lost
        if rng.random() < corrupt_rate:
            raw[rng.randrange(len(raw))] ^= 0xFF       # bit corruption -> CRC reject
        recv_time = t + 0.12 + rng.uniform(0, 0.05)    # latency + jitter
        raw_packets.append((recv_time, bytes(raw)))
        if rng.random() < duplicate_rate:
            raw_packets.append((recv_time + 0.03, bytes(raw)))

    # Out-of-order arrival: shuffle inside small windows, keep recv times sorted.
    arrivals: list[tuple[float, bytes]] = []
    for i in range(0, len(raw_packets), reorder_window):
        window = raw_packets[i:i + reorder_window]
        times = sorted(rt for rt, _ in window)
        shuffled = [raw for _, raw in window]
        rng.shuffle(shuffled)
        arrivals.extend(zip(times, shuffled))
    link.arrivals = arrivals
    return link
