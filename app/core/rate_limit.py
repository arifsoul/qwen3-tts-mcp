"""Async-safe per-key token bucket rate limiter."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass
class _Bucket:
    tokens: float
    last_refill: float


class TokenBucketRateLimiter:
    def __init__(self, default_rpm: int = 60, default_burst: int = 15) -> None:
        self.default_rpm = max(1, default_rpm)
        self.default_burst = max(1, default_burst)
        self._buckets: Dict[str, _Bucket] = {}
        self._lock = asyncio.Lock()

    async def check(
        self,
        identifier: str,
        rpm_override: Optional[int] = None,
    ) -> Tuple[bool, float, int]:
        """
        Consume 1 token for `identifier`.
        Returns: (allowed, retry_after_seconds, remaining_tokens)
        """
        rpm = max(1, rpm_override or self.default_rpm)
        rate_per_sec = rpm / 60.0
        capacity = float(max(self.default_burst, min(rpm, self.default_burst * 2)))
        now = time.monotonic()

        async with self._lock:
            bucket = self._buckets.get(identifier)
            if bucket is None:
                bucket = _Bucket(tokens=capacity, last_refill=now)
                self._buckets[identifier] = bucket
            else:
                elapsed = max(0.0, now - bucket.last_refill)
                bucket.tokens = min(capacity, bucket.tokens + elapsed * rate_per_sec)
                bucket.last_refill = now

            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return True, 0.0, int(bucket.tokens)

            needed = 1.0 - bucket.tokens
            retry_after = needed / rate_per_sec
            return False, round(retry_after, 2), 0
