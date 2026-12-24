"""Replay the received timeline at a chosen speed (0.25x slow-motion
post-flight review to 20x fast scan). Iteration yields
(replay_clock_s, frame); no sleeping unless play() is asked to."""
from __future__ import annotations

import time
from collections.abc import Iterator

from .receiver import Frame


class Replay:
    def __init__(self, frames: list[Frame], speed: float = 1.0,
                 start: float = 0.0, end: float | None = None):
        if speed <= 0:
            raise ValueError("speed must be positive")
        self.speed = speed
        self.frames = [f for f in frames
                       if f.time >= start and (end is None or f.time <= end)]

    def __iter__(self) -> Iterator[tuple[float, Frame]]:
        if not self.frames:
            return
        t0 = self.frames[0].time
        for frame in self.frames:
            yield (frame.time - t0) / self.speed, frame

    @property
    def duration_s(self) -> float:
        if len(self.frames) < 2:
            return 0.0
        return (self.frames[-1].time - self.frames[0].time) / self.speed

    def play(self, sleep: bool = False, max_sleep_s: float = 5.0) -> int:
        """Walk the replay; optionally sleep in real time (capped)."""
        count, last_clock = 0, 0.0
        for clock, _frame in self:
            if sleep:
                delay = min(clock - last_clock, max_sleep_s)
                if delay > 0:
                    time.sleep(delay)
            last_clock = clock
            count += 1
        return count
