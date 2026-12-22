"""Stop calling the native decoder on provable misses after repeated fallback."""

from __future__ import annotations

from .field_order import AnyOrderEncoder
from .imu import Encoder
from .motion_stream import MAX_LINE

LIMIT = 4


class SelectiveEncoder(AnyOrderEncoder):
    """A stream-local cost decision, never a reason to accept invalid input."""

    def __init__(self, previous: int = -1):
        super().__init__(previous)
        self.misses = 0
        self.bypassed = 0

    def encode(self, raw: bytes) -> bytes:
        if self.misses == LIMIT:
            if type(raw) is not bytes:
                raise ValueError("expected immutable sensor line")
            # Every directly supported line has one 'e' (leg) and no 'E'.
            # Use the strict original validator for everything else.
            if len(raw) <= MAX_LINE and (raw.count(b"e") != 1 or b"E" in raw):
                packet = Encoder.encode(self, raw)
                self.fallback += 1
                self.bypassed += 1
                return packet
        old = self.fallback
        packet = super().encode(raw)
        if packet:
            self.misses = 0 if old == self.fallback else min(self.misses + 1, LIMIT)
        return packet
