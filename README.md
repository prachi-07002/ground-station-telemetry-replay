# Ground Station Telemetry Replay & Anomaly Detector

A **simulation** of the ground-station side of a rocket flight: receiving
impaired telemetry, validating and reordering packets, filling gaps
(flagged as estimated), replaying the flight, detecting anomalies and
flight events, and producing a post-flight data-quality report.

No real hardware, no real flight data, no affiliation with any launch
provider. The flight, sensors, downlink impairments and injected faults
are all synthetic and seeded, so every number below is reproducible.

## Architecture

```
simulator.py    analytic flight profile (liftoff 2 s, apogee 1200 m at
                35 s, landing 58 s), 8 noisy channels at 10 Hz:
                altitude, velocity, attitude, battery, motor temp,
                avionics temp, pressure, accel; mode PAD..LANDED
                + injected sensor faults (ground truth kept for scoring)
                + impaired downlink: 4% loss, 1% corruption, 1%
                  duplicates, out-of-order windows, 800 ppm onboard
                  clock drift, one 2.5 s downlink gap (44.0-46.5 s)
      |  raw packets: sync | seq | packet_time | 8 channels | mode | CRC-16
      v
receiver.py     CRC validation (corrupt rejected, never repaired),
                dedupe by sequence number, reordering buffer,
                clock-drift estimate by linear regression,
                gap filling by linear interpolation -- every filled
                frame flagged estimated=True
      v
anomaly.py      4 detectors on measured frames only:
                threshold, rate-of-change, rolling z-score,
                cross-channel (smoothed d(altitude)/dt vs velocity)
                hits grouped into events; scored vs injected faults
events.py       liftoff, max-Q proxy (q = 0.5*rho*v^2), apogee, landing
replay.py       replay timeline at 0.25x-20x, optional real-time sleep
report.py       post-flight text + self-contained HTML report:
                data quality, channel health, events, anomalies
```

## Run it

```bash
python3 demo.py                          # seed-42 flight + 30 seeded repeats, writes report.html
python3 -m unittest discover -s tests -v # 21 tests
```

Requires Python 3.10+; NumPy is used only for repeat-run statistics in
the demo. Demo wall time measured at about 5 s on the build machine.

```python
from ground_station_telemetry_replay import run_pipeline, Replay
run = run_pipeline(seed=42)
print(run.received.pct_received, run.score.detected)
replay = Replay(run.received.frames, speed=20.0)   # 60 s flight in 3 s
```

## Measured results (actually run, 2026-12-24)

Seed-42 flight: 601 packets sent, **552 unique valid received (91.8%)**,
5 corrupt rejected by CRC, 4 duplicates dropped, 302 out-of-order
arrivals reordered, 23 gaps (longest 2.5 s, the injected downlink gap),
clock drift estimated **680 ppm vs 800 ppm true**.

Flight events detected: liftoff t=3.4 s (altitude > 5 m; true liftoff
2.0 s, the profile climbs slowly at first), max-Q proxy t=17.8 s
(q=1896 Pa at 586 m, 57.5 m/s), apogee t=35.2 s (1200.8 m, true
35.0 s / 1200 m), landing t=57.0 s (altitude back below 5 m).

Injected faults, seed 42: altitude bias detected with **0.00 s delay**
(rate + cross-channel), battery sag **0.00 s** (threshold + z-score),
motor overtemp **2.30 s** (threshold; the ramp needs time to cross
95 C). 3 false-alarm events on that flight.

30 seeded repeat flights (seeds 0-29):

| Metric | Measured |
|---|---|
| Packets received | mean 91.0% (min 89.4%, max 92.3%) |
| Corrupt rejected | mean 5.4 per flight |
| Injected faults detected | **89/90** (one altitude-bias missed, seed 16) |
| Detection delay | mean 0.87 s, max 3.10 s |
| False-alarm events | mean 2.20 per flight (max 6) |
| Tests | **21/21 passing** |

Per-fault delay: battery sag mean 0.01 s (threshold crossing is
immediate), altitude bias mean 0.32 s, motor overtemp mean 2.27 s
(ramp + threshold). Read the false alarms honestly: 2.2 events per
flight is the price of thresholds tight enough to catch the faults;
loosening them trades false alarms for missed/delayed detections.
That tradeoff, not a perfect score, is the real result.

## Honest limitations

- Analytic altitude profile and synthetic noise, not aerodynamics,
  not a real vehicle, not real radio/link behaviour.
- Gap filling is linear interpolation: fine for a dashboard, wrong
  during fast dynamics, which is why filled frames are flagged
  estimated and excluded from anomaly detection.
- Detectors are classical (threshold/rate/z-score/consistency), no ML.
  Thresholds were tuned against this simulator's noise levels;
  differencing noisy samples amplifies noise by 1/dt, so rate limits
  sit well above noise-derivative levels and below fault steps.
- Clock-drift estimate uses receive times with simulated latency/jitter,
  hence 680 vs 800 ppm; a real system would need tighter time sync.
- Max-Q is a proxy from the pressure channel, not a loads analysis.

## Explain it in an interview

**60-second pitch:** "I built a simulated ground station for rocket
telemetry. The downlink loses, corrupts, duplicates and reorders
packets and the onboard clock drifts, so the receiver validates CRCs,
dedupes and reorders by sequence number, estimates clock drift, and
fills gaps by interpolation that is explicitly flagged as estimated
and excluded from alarms. On top of that I run four anomaly detectors
-- threshold, rate-of-change, rolling z-score, and a cross-channel
check that altitude derivative matches reported velocity -- and score
them against injected faults over 30 seeded flights: 89 of 90 faults
detected, mean delay 0.87 seconds, about 2 false-alarm events per
flight. It also detects liftoff, max-Q proxy, apogee and landing, and
writes a post-flight data-quality report."

**Likely questions:**
1. *Why CRC instead of just trusting the link?* Corruption must be
   detected and rejected, never silently repaired into fake data;
   CRC-16/CCITT catches burst errors cheaply, check value 0x29B1.
2. *Why flag interpolated frames?* Interpolated values are invented;
   alarming on them, or hiding a gap with them, corrupts both the
   report and the detector statistics.
3. *Why four detectors?* Each catches a different failure shape:
   threshold = out of limits, rate = step/jump, z-score = drift from
   recent behaviour, cross-channel = sensors disagreeing with physics.
4. *Why false alarms at all?* Noise derivatives and tight thresholds;
   the operating point is a tradeoff you choose and measure, here
   89/90 detected at 2.2 false events per flight.
5. *What would break on real hardware?* Real link timing, bursty
   loss, sensor biases that drift slowly, time sync, and thresholds
   that need flight-data calibration instead of simulator tuning.
