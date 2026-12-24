"""Post-flight report: data-quality metrics, channel health, event
timeline and anomaly list, as text and as a self-contained HTML page."""
from __future__ import annotations

import html

from .anomaly import AnomalyEvent, Score
from .events import FlightEvent
from .packets import CHANNELS
from .receiver import ReceiveResult


def channel_health(result: ReceiveResult) -> dict[str, dict[str, float]]:
    health = {}
    measured = [f for f in result.frames if not f.estimated]
    for name in CHANNELS:
        values = [f.channels[name] for f in measured]
        if values:
            health[name] = {"min": min(values), "max": max(values),
                            "mean": sum(values) / len(values)}
    return health


def text_report(result: ReceiveResult, events: list[FlightEvent],
                anomaly_events: list[AnomalyEvent], score: Score,
                true_drift_ppm: float) -> str:
    lines = [
        "POST-FLIGHT TELEMETRY REPORT (simulation)",
        "=" * 52,
        "Data quality",
        f"  packets sent            {result.sent}",
        f"  unique valid received   {result.received} ({result.pct_received:.1f}%)",
        f"  corrupt rejected (CRC)  {result.corrupt_rejected}",
        f"  duplicates dropped      {result.duplicates}",
        f"  out-of-order arrivals   {result.out_of_order}",
        f"  gaps                    {len(result.gaps)} "
        f"(longest {result.longest_gap_s:.1f} s, gap-filled frames flagged estimated)",
        f"  clock drift est.        {result.clock_drift_ppm_est:.0f} ppm "
        f"(true {true_drift_ppm:.0f} ppm)",
        "",
        "Channel health (measured frames only)",
    ]
    for name, stats in channel_health(result).items():
        lines.append(f"  {name:<18} min {stats['min']:9.2f}  "
                     f"max {stats['max']:9.2f}  mean {stats['mean']:9.2f}")
    lines += ["", "Flight events"]
    lines += [f"  t={e.time:5.1f}s  {e.name:<12} {e.detail}" for e in events]
    lines += ["", f"Anomaly events ({len(anomaly_events)})"]
    lines += [f"  t={e.start:5.1f}-{e.end:5.1f}s  {e.channel:<18} "
              f"{e.detector:<14} x{e.count}" for e in anomaly_events]
    lines += ["", "Injected-fault scoring"]
    lines += [f"  detected {fault.name:<16} delay {delay:.2f} s"
              for fault, delay in score.detected]
    lines += [f"  MISSED   {fault.name}" for fault in score.missed]
    lines.append(f"  false-alarm events: {len(score.false_alarm_events)}")
    return "\n".join(lines)


def html_report(result: ReceiveResult, events: list[FlightEvent],
                anomaly_events: list[AnomalyEvent], score: Score,
                true_drift_ppm: float) -> str:
    def rows(items: list[str]) -> str:
        return "\n".join(f"<tr>{item}</tr>" for item in items)

    health_rows = rows([
        f"<td>{html.escape(name)}</td><td>{s['min']:.2f}</td>"
        f"<td>{s['max']:.2f}</td><td>{s['mean']:.2f}</td>"
        for name, s in channel_health(result).items()])
    event_rows = rows([
        f"<td>{e.time:.1f}s</td><td>{html.escape(e.name)}</td>"
        f"<td>{html.escape(e.detail)}</td>" for e in events])
    anomaly_rows = rows([
        f"<td>{e.start:.1f}-{e.end:.1f}s</td><td>{html.escape(e.channel)}</td>"
        f"<td>{html.escape(e.detector)}</td><td>{e.count}</td>"
        for e in anomaly_events])
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Post-flight telemetry report (simulation)</title>
<style>body{{font-family:system-ui,sans-serif;margin:2rem;color:#222}}
table{{border-collapse:collapse;margin:1rem 0}}td,th{{border:1px solid #ccc;padding:.3rem .6rem}}
h1{{font-size:1.3rem}}</style></head><body>
<h1>Post-flight telemetry report (simulation)</h1>
<p>Received {result.received}/{result.sent} unique valid packets
({result.pct_received:.1f}%), {result.corrupt_rejected} corrupt rejected,
{result.duplicates} duplicates, {result.out_of_order} out-of-order,
{len(result.gaps)} gaps (longest {result.longest_gap_s:.1f} s).
Clock drift estimated {result.clock_drift_ppm_est:.0f} ppm
(true {true_drift_ppm:.0f} ppm). Gap-filled frames are flagged estimated
and excluded from anomaly detection.</p>
<h2>Channel health (measured only)</h2>
<table><tr><th>channel</th><th>min</th><th>max</th><th>mean</th></tr>{health_rows}</table>
<h2>Flight events</h2>
<table><tr><th>time</th><th>event</th><th>detail</th></tr>{event_rows}</table>
<h2>Anomaly events</h2>
<table><tr><th>time</th><th>channel</th><th>detector</th><th>hits</th></tr>{anomaly_rows}</table>
<p>Injected faults detected: {len(score.detected)}/{len(score.detected) + len(score.missed)};
false-alarm events: {len(score.false_alarm_events)}.</p>
</body></html>
"""
