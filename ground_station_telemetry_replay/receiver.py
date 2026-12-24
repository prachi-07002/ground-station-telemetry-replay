"""Ground-station receiver: validate, dedupe, reorder, estimate clock drift,
and fill gaps by interpolation -- always flagged as estimated, never
presented as measured data."""
from __future__ import annotations

from dataclasses import dataclass, field

from .packets import CHANNELS, Packet, PacketError, decode
from .simulator import DT, T_END


@dataclass
class Frame:
    seq: int
    time: float                       # ground-truth-aligned sample time (seq * DT)
    channels: dict[str, float]
    mode: str
    estimated: bool = False           # True if gap-filled by interpolation


@dataclass
class ReceiveResult:
    frames: list[Frame] = field(default_factory=list)   # full timeline, gaps filled
    received: int = 0          # unique valid packets
    corrupt_rejected: int = 0
    duplicates: int = 0
    out_of_order: int = 0
    sent: int = 0
    gaps: list[tuple[float, float, int]] = field(default_factory=list)  # start,end,missing
    clock_drift_ppm_est: float = 0.0

    @property
    def pct_received(self) -> float:
        return 100.0 * self.received / self.sent if self.sent else 0.0

    @property
    def longest_gap_s(self) -> float:
        return max((end - start for start, end, _ in self.gaps), default=0.0)


def receive(arrivals: list[tuple[float, bytes]], sent: int) -> ReceiveResult:
    result = ReceiveResult(sent=sent)
    by_seq: dict[int, Packet] = {}
    highest_seen = -1
    for recv_time, raw in arrivals:
        try:
            packet = decode(raw)
        except PacketError:
            result.corrupt_rejected += 1
            continue
        packet.recv_time = recv_time
        if packet.seq in by_seq:
            result.duplicates += 1
            continue
        if packet.seq < highest_seen:
            result.out_of_order += 1
        highest_seen = max(highest_seen, packet.seq)
        by_seq[packet.seq] = packet
    result.received = len(by_seq)

    # Clock drift: regress onboard packet_time against ground receive time.
    pts = [(p.recv_time, p.packet_time) for p in by_seq.values() if p.recv_time is not None]
    if len(pts) > 2:
        mx = sum(x for x, _ in pts) / len(pts)
        my = sum(y for _, y in pts) / len(pts)
        denom = sum((x - mx) ** 2 for x, _ in pts)
        if denom:
            slope = sum((x - mx) * (y - my) for x, y in pts) / denom
            result.clock_drift_ppm_est = (slope - 1.0) * 1e6

    # Reordering buffer output = sorted by sequence; fill missing sequences.
    n = int(T_END / DT) + 1
    frames: list[Frame] = []
    seq = 0
    while seq < n:
        if seq in by_seq:
            p = by_seq[seq]
            frames.append(Frame(seq, seq * DT, dict(p.channels), p.mode))
            seq += 1
        else:
            start = seq
            while seq < n and seq not in by_seq:
                seq += 1
            end = seq - 1
            result.gaps.append((start * DT, end * DT, end - start + 1))
            before = by_seq.get(start - 1)
            after = by_seq.get(seq)
            for missing in range(start, seq):
                if before is not None and after is not None:
                    frac = (missing - (start - 1)) / (seq - (start - 1))
                    channels = {name: before.channels[name]
                                + frac * (after.channels[name] - before.channels[name])
                                for name in CHANNELS}
                    mode = before.mode
                elif before is not None:
                    channels, mode = dict(before.channels), before.mode
                elif after is not None:
                    channels, mode = dict(after.channels), after.mode
                else:
                    channels = {name: 0.0 for name in CHANNELS}
                    mode = "PAD"
                frames.append(Frame(missing, missing * DT, channels, mode, estimated=True))
    result.frames = frames
    return result
