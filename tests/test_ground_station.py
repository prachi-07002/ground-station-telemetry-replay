import unittest

from ground_station_telemetry_replay import (
    Packet, PacketError, Replay, crc16, decode, run_pipeline, simulate,
)
from ground_station_telemetry_replay.anomaly import detect, group_events, score
from ground_station_telemetry_replay.events import detect_events
from ground_station_telemetry_replay.packets import CHANNELS
from ground_station_telemetry_replay.receiver import Frame, receive
from ground_station_telemetry_replay.report import html_report, text_report
from ground_station_telemetry_replay.simulator import truth


def make_packet(seq=0, **overrides):
    channels = {name: 1.0 for name in CHANNELS}
    channels.update({"battery_v": 16.5, "pressure_kpa": 100.0})
    channels.update(overrides)
    return Packet(seq=seq, packet_time=seq * 0.1, channels=channels, mode="ASCENT")


class TestPackets(unittest.TestCase):
    def test_crc_known_vector(self):
        self.assertEqual(crc16(b"123456789"), 0x29B1)

    def test_round_trip(self):
        packet = make_packet(seq=7, altitude_m=123.5)
        decoded = decode(packet.encode())
        self.assertEqual(decoded.seq, 7)
        self.assertAlmostEqual(decoded.channels["altitude_m"], 123.5)
        self.assertEqual(decoded.mode, "ASCENT")

    def test_corruption_rejected(self):
        raw = bytearray(make_packet().encode())
        raw[10] ^= 0xFF
        with self.assertRaises(PacketError):
            decode(bytes(raw))

    def test_bad_length_rejected(self):
        with self.assertRaises(PacketError):
            decode(b"\x47\x53short")


class TestSimulator(unittest.TestCase):
    def test_truth_profile(self):
        self.assertEqual(truth(0.0)[2], "PAD")
        alt, vel, _ = truth(35.0)
        self.assertAlmostEqual(alt, 1200.0, places=6)
        self.assertAlmostEqual(vel, 0.0, places=6)
        self.assertEqual(truth(59.0)[2], "LANDED")

    def test_deterministic_per_seed(self):
        a, b = simulate(seed=3), simulate(seed=3)
        self.assertEqual(a.arrivals, b.arrivals)

    def test_impairments_present(self):
        link = simulate(seed=42)
        self.assertEqual(link.sent, 601)
        self.assertLess(len(link.arrivals), link.sent + 20)
        self.assertEqual(len(link.faults), 3)


class TestReceiver(unittest.TestCase):
    def test_dedupe_and_corrupt_counted(self):
        good = make_packet(seq=0).encode()
        bad = bytearray(make_packet(seq=1).encode())
        bad[12] ^= 0xFF
        result = receive([(0.1, good), (0.2, good), (0.3, bytes(bad))], sent=601)
        self.assertEqual(result.received, 1)
        self.assertEqual(result.duplicates, 1)
        self.assertEqual(result.corrupt_rejected, 1)

    def test_reordering_restores_sequence(self):
        arrivals = [(0.1 * i, make_packet(seq=s).encode())
                    for i, s in enumerate([2, 0, 1, 4, 3])]
        result = receive(arrivals, sent=601)
        self.assertGreater(result.out_of_order, 0)
        self.assertEqual([f.seq for f in result.frames[:5]], [0, 1, 2, 3, 4])

    def test_gap_filled_and_flagged_estimated(self):
        arrivals = [(0.0, make_packet(seq=0, altitude_m=0.0).encode()),
                    (0.3, make_packet(seq=3, altitude_m=30.0).encode())]
        result = receive(arrivals, sent=601)
        filled = result.frames[1]
        self.assertTrue(filled.estimated)
        self.assertAlmostEqual(filled.channels["altitude_m"], 10.0)
        self.assertFalse(result.frames[0].estimated)

    def test_clock_drift_estimated(self):
        run = run_pipeline(seed=42)
        self.assertAlmostEqual(run.received.clock_drift_ppm_est, 800.0, delta=250.0)


class TestAnomalyAndEvents(unittest.TestCase):
    def test_threshold_detector(self):
        frame = Frame(0, 0.0, {**{n: 1.0 for n in CHANNELS},
                               "battery_v": 10.0, "pressure_kpa": 100.0}, "ASCENT")
        hits = detect([frame])
        self.assertTrue(any(h.detector == "threshold" and h.channel == "battery_v"
                            for h in hits))

    def test_estimated_frames_excluded(self):
        frame = Frame(0, 0.0, {**{n: 1.0 for n in CHANNELS},
                               "battery_v": 10.0, "pressure_kpa": 100.0},
                      "ASCENT", estimated=True)
        self.assertEqual(detect([frame]), [])

    def test_cross_channel_detector(self):
        base = {n: 1.0 for n in CHANNELS}
        base.update({"battery_v": 16.5, "pressure_kpa": 100.0, "velocity_mps": 0.0})
        frames = [Frame(i, i * 0.1, dict(base, altitude_m=100.0), "ASCENT")
                  for i in range(5)]
        frames.append(Frame(5, 0.5, dict(base, altitude_m=130.0), "ASCENT"))
        hits = detect(frames)
        self.assertTrue(any(h.detector == "cross_channel" for h in hits))

    def test_grouping_merges_consecutive(self):
        run = run_pipeline(seed=42)
        self.assertLess(len(run.anomaly_events), 60)
        for event in run.anomaly_events:
            self.assertGreaterEqual(event.count, 1)

    def test_injected_faults_detected_seed42(self):
        run = run_pipeline(seed=42)
        self.assertEqual(len(run.score.detected), 3)
        self.assertEqual(run.score.missed, [])
        for _fault, delay in run.score.detected:
            self.assertLess(delay, 3.0)

    def test_flight_events_found(self):
        run = run_pipeline(seed=42)
        names = [e.name for e in run.flight_events]
        self.assertEqual(names, ["liftoff", "max_q_proxy", "apogee", "landing"])
        times = [e.time for e in run.flight_events]
        self.assertEqual(times, sorted(times))
        apogee = run.flight_events[2]
        self.assertAlmostEqual(apogee.time, 35.0, delta=1.0)


class TestReplayAndReport(unittest.TestCase):
    def test_replay_speed_scaling(self):
        run = run_pipeline(seed=42)
        fast = Replay(run.received.frames, speed=20.0)
        slow = Replay(run.received.frames, speed=0.5)
        self.assertAlmostEqual(fast.duration_s * 40, slow.duration_s, delta=0.01)
        self.assertEqual(fast.play(), len(run.received.frames))

    def test_replay_rejects_bad_speed(self):
        with self.assertRaises(ValueError):
            Replay([], speed=0)

    def test_reports_render(self):
        run = run_pipeline(seed=42)
        text = text_report(run.received, run.flight_events, run.anomaly_events,
                           run.score, run.link.clock_drift_ppm)
        self.assertIn("Data quality", text)
        self.assertIn("apogee", text)
        page = html_report(run.received, run.flight_events, run.anomaly_events,
                           run.score, run.link.clock_drift_ppm)
        self.assertIn("<table>", page)
        self.assertIn("simulation", page)

    def test_pipeline_deterministic(self):
        a, b = run_pipeline(seed=9), run_pipeline(seed=9)
        self.assertEqual(a.received.received, b.received.received)
        self.assertEqual(len(a.anomaly_events), len(b.anomaly_events))


if __name__ == "__main__":
    unittest.main()
