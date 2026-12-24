"""Flight-event detection from the received timeline: liftoff, max-Q proxy,
apogee, landing. Max-Q uses dynamic pressure q = 0.5 * rho * v^2 with
rho from the pressure channel (ideal gas, sea-level temperature approx)."""
from __future__ import annotations

from dataclasses import dataclass

from .receiver import Frame


@dataclass
class FlightEvent:
    name: str
    time: float
    detail: str


def detect_events(frames: list[Frame]) -> list[FlightEvent]:
    events: list[FlightEvent] = []
    liftoff = next((f for f in frames if f.channels["altitude_m"] > 5.0), None)
    if liftoff:
        events.append(FlightEvent("liftoff", liftoff.time,
                                  f"altitude passed 5 m ({liftoff.channels['altitude_m']:.1f} m)"))
    ascent = [f for f in frames if f.channels["velocity_mps"] > 0]
    if ascent:
        def dynamic_pressure(f: Frame) -> float:
            rho = f.channels["pressure_kpa"] * 1000.0 / (287.0 * 288.0)
            return 0.5 * rho * f.channels["velocity_mps"] ** 2
        maxq = max(ascent, key=dynamic_pressure)
        events.append(FlightEvent("max_q_proxy", maxq.time,
                                  f"q={dynamic_pressure(maxq):.0f} Pa at "
                                  f"{maxq.channels['altitude_m']:.0f} m, "
                                  f"{maxq.channels['velocity_mps']:.1f} m/s"))
    if frames:
        apogee = max(frames, key=lambda f: f.channels["altitude_m"])
        events.append(FlightEvent("apogee", apogee.time,
                                  f"{apogee.channels['altitude_m']:.1f} m"))
        after_apogee = [f for f in frames if f.time > apogee.time]
        landing = next((f for f in after_apogee
                        if f.channels["altitude_m"] < 5.0), None)
        if landing:
            events.append(FlightEvent("landing", landing.time,
                                      f"altitude back below 5 m, "
                                      f"vz={landing.channels['velocity_mps']:.1f} m/s"))
    return sorted(events, key=lambda e: e.time)
