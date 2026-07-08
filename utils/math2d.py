from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Tuple


@dataclass(slots=True)
class Point:
    x: float
    y: float

    def as_int(self) -> tuple[int, int]:
        return int(self.x), int(self.y)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * clamp(t, 0.0, 1.0)


def distance(a: Point, b: Point) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def midpoint(points: Iterable[Point]) -> Point:
    pts = list(points)
    if not pts:
        return Point(0, 0)
    return Point(sum(p.x for p in pts) / len(pts), sum(p.y for p in pts) / len(pts))


def polar(center: Point, radius: float, angle: float) -> Point:
    return Point(center.x + math.cos(angle) * radius, center.y + math.sin(angle) * radius)


def angle_between(a: Point, b: Point) -> float:
    return math.atan2(b.y - a.y, b.x - a.x)


def normalized(vx: float, vy: float) -> tuple[float, float]:
    length = math.hypot(vx, vy)
    if length <= 1e-6:
        return 0.0, 0.0
    return vx / length, vy / length


def safe_radius(r: float) -> int:
    """cv2.circle asserts radius >= 0 and will hard-crash on negatives.
    cv2.ellipse tolerates 0 but circle does not — always route radii through here."""
    return max(1, int(r))
