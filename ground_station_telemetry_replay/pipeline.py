"""End-to-end pipeline: simulate -> receive -> detect -> events -> score."""
from __future__ import annotations

from dataclasses import dataclass

from .anomaly import AnomalyEvent, Score, detect, group_events, score
from .events import FlightEvent, detect_events
from .receiver import ReceiveResult, receive
from .simulator import Downlink, simulate


@dataclass
class RunResult:
    link: Downlink
    received: ReceiveResult
    anomaly_events: list[AnomalyEvent]
    flight_events: list[FlightEvent]
    score: Score


def run_pipeline(seed: int = 42, **simulate_kwargs) -> RunResult:
    link = simulate(seed=seed, **simulate_kwargs)
    received = receive(link.arrivals, link.sent)
    anomaly_events = group_events(detect(received.frames))
    return RunResult(
        link=link,
        received=received,
        anomaly_events=anomaly_events,
        flight_events=detect_events(received.frames),
        score=score(anomaly_events, link.faults),
    )
