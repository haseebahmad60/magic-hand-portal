from __future__ import annotations

import math
import random
import cv2
import numpy as np

from effects.base import BaseEffect
from effects.particles import ParticleSystem
from utils.math2d import polar
from effects.common import get_effect_center, get_adaptive_radius


class PortalEffect(BaseEffect):
    name = "portal"

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.radius = float(self.cfg.get("base_radius", 105))
        self.target_radius = self.radius
        self.color = tuple(self.cfg.get("color", [60, 190, 255]))
        self.secondary = tuple(self.cfg.get("secondary_color", [255, 160, 40]))
        self.particles = ParticleSystem(gravity=0.0)
        self.intensity = 0.0
        self.phase = 0.0
        self.spawn_burst_flag = False

    def on_enter(self):
        self.spawn_burst_flag = True

    def on_exit(self):
        self.spawn_burst_flag = False

    def reset(self):
        self.particles.clear()
        self.spawn_burst_flag = False
        self.intensity = 0.0
        self.phase = 0.0
        self.radius = float(self.cfg.get("base_radius", 105))
        self.target_radius = self.radius

    def update(self, dt, hands, gesture):
        active = bool(hands) and gesture.stable_name in {"portal", "open_palm"}
        self.intensity += (1.0 if active else -1.8) * dt
        self.intensity = max(0.0, min(1.0, self.intensity))
        self.phase += dt

        if hands:
            self.target_radius = get_adaptive_radius(
                hands,
                self.cfg.get("base_radius", 105),
                multiplier_2hands=0.42,
                min_2hands=80.0,
                max_2hands=260.0,
                ref_1hand=92.0,
                min_1hand_scale=0.85,
                max_1hand_scale=1.35
            )
            self.radius += (self.target_radius - self.radius) * min(1.0, dt * 8)
            
            if self.intensity > 0.15:
                center = get_effect_center(hands)
                if self.spawn_burst_flag:
                    self.particles.spawn_burst(center, self.color, 20, speed=100)
                    self.spawn_burst_flag = False
                self.particles.spawn_ring(
                    center,
                    self.radius,
                    self.color,
                    int(4 + 10 * self.intensity),
                    speed=70 + 70 * self.intensity
                )

        self.particles.update(dt, hands)

    def render(self, frame, layer, hands, gesture, t):
        if not hands or self.intensity <= 0.01:
            self.particles.render(layer)
            return

        c = get_effect_center(hands)
        inten = self.intensity
        r = self.radius * (0.4 + 0.6 * inten) * (0.92 + 0.06 * math.sin(t * 4))
        color = tuple(int(v * inten) for v in self.color)
        sec = tuple(int(v * inten) for v in self.secondary)
        center = c.as_int()

        # Main rune rings
        for i, mul in enumerate([1.0, 0.78, 1.24, 0.52]):
            rr = int(r * mul)
            thick = 1 + int(2 * inten)
            start = int((t * (70 + i * 25) * ((-1) ** i)) % 360)
            cv2.ellipse(layer, center, (rr, rr), 0, start, start + 245 - i * 28, color if i % 2 == 0 else sec, thick, cv2.LINE_AA)
            cv2.ellipse(layer, center, (rr, max(10, int(rr * 0.68))), 0, start + 45, start + 180, sec if i % 2 == 0 else color, 1, cv2.LINE_AA)

        # Rune ticks and geometric star/polygons
        pts_outer = []
        for k in range(36):
            a = t * 1.8 + k * math.tau / 36
            p1 = polar(c, r * 0.93, a)
            p2 = polar(c, r * (1.02 + 0.1 * (k % 3 == 0)), a)
            col = sec if k % 3 == 0 else color
            cv2.line(layer, p1.as_int(), p2.as_int(), col, 1 + (k % 3 == 0), cv2.LINE_AA)
            if k % 6 == 0:
                pts_outer.append(p2.as_int())

        if len(pts_outer) >= 3:
            cv2.polylines(layer, [np.array(pts_outer, dtype=np.int32)], True, color, 1, cv2.LINE_AA)
            cv2.polylines(layer, [np.array(pts_outer[::2] + pts_outer[1::2], dtype=np.int32)], True, sec, 1, cv2.LINE_AA)

        # Inner chaotic lightning
        for _ in range(8):
            a1 = random.random() * math.tau
            a2 = a1 + random.uniform(1.4, 3.8)
            p1 = polar(c, r * random.uniform(0.15, 0.68), a1)
            p2 = polar(c, r * random.uniform(0.18, 0.72), a2)
            cv2.line(layer, p1.as_int(), p2.as_int(), sec, 1, cv2.LINE_AA)

        self.particles.render(layer)

