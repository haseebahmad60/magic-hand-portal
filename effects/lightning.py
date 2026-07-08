from __future__ import annotations

import random
import math
import cv2

from effects.base import BaseEffect
from utils.math2d import Point, distance, normalized


class LightningEffect(BaseEffect):
    name = "lightning"

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.color = tuple(self.cfg.get("color", [255, 230, 80]))
        self.secondary = tuple(self.cfg.get("secondary_color", [255, 255, 255]))
        self.trail: list[Point] = []
        self.intensity = 0.0

    def on_enter(self):
        pass

    def reset(self):
        self.trail.clear()
        self.intensity = 0.0

    def update(self, dt, hands, gesture):
        active = bool(hands) and gesture.stable_name in {"point", "lightning"}
        self.intensity = max(0.0, min(1.0, self.intensity + (2.5 if active else -2.0) * dt))
        if active and hands:
            self.trail.append(hands[0].index_tip)
            self.trail = self.trail[-36:]
        elif self.trail:
            keep = len(self.trail) - int(90 * dt)
            self.trail = self.trail[-keep:] if keep > 0 else []

    def _jagged(self, a: Point, b: Point, steps=8):
        pts = [a]
        dx, dy = b.x - a.x, b.y - a.y
        nx, ny = normalized(-dy, dx)
        for i in range(1, steps):
            t = i / steps
            off = random.uniform(-18, 18) * (1 - abs(0.5 - t))
            pts.append(Point(a.x + dx * t + nx * off, a.y + dy * t + ny * off))
        pts.append(b)
        return pts

    def render(self, frame, layer, hands, gesture, t):
        if self.intensity <= 0.01:
            return
        pts = self.trail
        for i in range(1, len(pts)):
            alpha = i / len(pts)
            col = tuple(int(v * alpha * self.intensity) for v in self.color)
            cv2.line(layer, pts[i - 1].as_int(), pts[i].as_int(), col, max(1, int(5 * alpha)), cv2.LINE_AA)
        if hands and gesture.stable_name in {"point", "lightning"}:
            tip = hands[0].index_tip
            for _ in range(int(self.cfg.get("bolts", 9))):
                end = Point(tip.x + random.uniform(-180, 180), tip.y + random.uniform(-150, 150))
                jag = self._jagged(tip, end, steps=random.randint(5, 10))
                for a, b in zip(jag, jag[1:]):
                    cv2.line(layer, a.as_int(), b.as_int(), self.secondary if random.random() < .35 else self.color, 1, cv2.LINE_AA)

