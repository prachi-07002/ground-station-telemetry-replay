"""Anomaly detection on the received timeline.

Four complementary detectors, because no single one catches everything:
- threshold: channel outside a physical limit
- rate-of-change: channel jumps faster than physically plausible
- rolling z-score: channel deviates from its recent history
- cross-channel consistency: d(altitude)/dt should match reported velocity
Estimated (gap-filled) frames are excluded from detection: interpolated
data must not generate or mask alarms.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .receiver import Frame
from .simulator import DT, Fault

THRESHOLDS = {           # channel -> (low, high)
    "battery_v": (14.5, 17.5),
    "motor_temp_c": (-10.0, 95.0),
    "avionics_temp_c": (-10.0, 60.0),
    "attitude_deg": (-25.0, 25.0),
    "pressure_kpa": (70.0, 105.0),
}
MAX_RATE = {             # channel -> max plausible |change| per second
    # Set well above sensor-noise derivative levels (differencing noisy
    # samples amplifies noise by 1/dt) but below injected-fault steps.
    "altitude_m": 120.0, "velocity_mps": 60.0, "battery_v": 2.0,
    "motor_temp_c": 30.0, "pressure_kpa": 3.0,
}
ZSCORE_CHANNELS = ("battery_v", "motor_temp_c", "avionics_temp_c")
CROSS_CHANNEL_TOL = 6.0  # m/s mismatch between smoothed d(alt)/dt and velocity
CROSS_CHANNEL_LAG = 5    # frames (0.5 s) over which altitude is differenced,
                         # so altitude noise does not swamp the derivative


@dataclass
class Anomaly:
    time: float
    channel: str
    detector: str
    value: float
    detail: str


def detect(frames: list[Frame], zscore_limit: float = 6.0,
           window: int = 50) -> list[Anomaly]:
    anomalies: list[Anomaly] = []
    history: dict[str, list[float]] = {name: [] for name in ZSCORE_CHANNELS}
    prev: Frame | None = None
    recent: list[Frame] = []   # last measured frames, for smoothed derivative
    for frame in frames:
        if frame.estimated:
            prev = None
            recent = []
            continue
        for name, (low, high) in THRESHOLDS.items():
            value = frame.channels[name]
            if value < low or value > high:
                anomalies.append(Anomaly(frame.time, name, "threshold", value,
                                         f"{value:.2f} outside [{low}, {high}]"))
        if prev is not None:
            for name, max_rate in MAX_RATE.items():
                rate = abs(frame.channels[name] - prev.channels[name]) / DT
                if rate > max_rate:
                    anomalies.append(Anomaly(frame.time, name, "rate", rate,
                                             f"|d{name}/dt|={rate:.1f}/s > {max_rate}/s"))
        if len(recent) >= CROSS_CHANNEL_LAG:
            lagged = recent[-CROSS_CHANNEL_LAG]
            if frame.seq - lagged.seq == CROSS_CHANNEL_LAG:
                dalt_dt = ((frame.channels["altitude_m"]
                            - lagged.channels["altitude_m"])
                           / (CROSS_CHANNEL_LAG * DT))
                mismatch = abs(dalt_dt - frame.channels["velocity_mps"])
                if mismatch > CROSS_CHANNEL_TOL:
                    anomalies.append(Anomaly(
                        frame.time, "altitude_m", "cross_channel", mismatch,
                        f"smoothed d(alt)/dt vs velocity mismatch {mismatch:.1f} m/s"))
        for name in ZSCORE_CHANNELS:
            hist = history[name]
            if len(hist) >= 20:
                mean = sum(hist) / len(hist)
                var = sum((x - mean) ** 2 for x in hist) / len(hist)
                std = math.sqrt(var)
                if std > 1e-9:
                    z = abs(frame.channels[name] - mean) / std
                    if z > zscore_limit:
                        anomalies.append(Anomaly(frame.time, name, "zscore", z,
                                                 f"z={z:.1f} vs rolling mean {mean:.2f}"))
            hist.append(frame.channels[name])
            if len(hist) > window:
                hist.pop(0)
        prev = frame
        recent.append(frame)
        if len(recent) > CROSS_CHANNEL_LAG + 1:
            recent.pop(0)
    return anomalies


@dataclass
class AnomalyEvent:
    start: float
    end: float
    channel: str
    detector: str
    count: int


def group_events(anomalies: list[Anomaly], merge_gap_s: float = 1.0) -> list[AnomalyEvent]:
    """Merge consecutive hits on the same channel/detector into one event,
    so a 3-second fault counts once, not 30 times."""
    events: list[AnomalyEvent] = []
    for anomaly in sorted(anomalies, key=lambda a: (a.channel, a.detector, a.time)):
        if (events and events[-1].channel == anomaly.channel
                and events[-1].detector == anomaly.detector
                and anomaly.time - events[-1].end <= merge_gap_s):
            events[-1].end = anomaly.time
            events[-1].count += 1
        else:
            events.append(AnomalyEvent(anomaly.time, anomaly.time,
                                       anomaly.channel, anomaly.detector, 1))
    return sorted(events, key=lambda e: e.start)


@dataclass
class Score:
    detected: list[tuple[Fault, float]]   # fault, detection delay s
    missed: list[Fault]
    false_alarm_events: list[AnomalyEvent]


def score(events: list[AnomalyEvent], faults: list[Fault]) -> Score:
    detected, missed = [], []
    for fault in faults:
        hits = [e for e in events if e.channel == fault.channel
                and fault.start - 0.5 <= e.start <= fault.end + 1.0]
        if hits:
            detected.append((fault, max(0.0, min(e.start for e in hits) - fault.start)))
        else:
            missed.append(fault)
    false_alarms = [e for e in events
                    if not any(e.channel == f.channel
                               and f.start - 0.5 <= e.start <= f.end + 1.0
                               for f in faults)]
    return Score(detected, missed, false_alarms)
