#!/usr/bin/env python3
"""Demo: one seeded flight end-to-end, then 30 seeded repeat runs.

Writes report.html (post-flight report for the seed-42 flight) next to
this file. Simulation only -- no real hardware, no real flight data.
"""
from pathlib import Path

import numpy as np

from ground_station_telemetry_replay import Replay, run_pipeline
from ground_station_telemetry_replay.report import html_report, text_report


def main() -> None:
    run = run_pipeline(seed=42)
    print(text_report(run.received, run.flight_events, run.anomaly_events,
                      run.score, run.link.clock_drift_ppm))
    replay = Replay(run.received.frames, speed=20.0)
    print(f"\nReplay check: {len(replay.frames)} frames at 20x "
          f"= {replay.duration_s:.1f} s of replay clock")

    out = Path(__file__).with_name("report.html")
    out.write_text(html_report(run.received, run.flight_events,
                               run.anomaly_events, run.score,
                               run.link.clock_drift_ppm), encoding="utf-8")
    print(f"HTML report written to {out.name}")

    print("\nSeeded repeat runs (30 flights, seeds 0-29)")
    pct, corrupt, false_alarms, delays, detected, total_faults = [], [], [], [], 0, 0
    for seed in range(30):
        r = run_pipeline(seed=seed)
        pct.append(r.received.pct_received)
        corrupt.append(r.received.corrupt_rejected)
        false_alarms.append(len(r.score.false_alarm_events))
        delays.extend(delay for _fault, delay in r.score.detected)
        detected += len(r.score.detected)
        total_faults += len(r.link.faults)
    print(f"  packets received     mean {np.mean(pct):.1f}%  "
          f"(min {np.min(pct):.1f}%, max {np.max(pct):.1f}%)")
    print(f"  corrupt rejected     mean {np.mean(corrupt):.1f} per flight")
    print(f"  injected faults      detected {detected}/{total_faults}")
    print(f"  detection delay      mean {np.mean(delays):.2f} s  "
          f"max {np.max(delays):.2f} s")
    print(f"  false-alarm events   mean {np.mean(false_alarms):.2f} per flight "
          f"(max {np.max(false_alarms)})")


if __name__ == "__main__":
    main()
