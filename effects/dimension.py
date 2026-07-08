from __future__ import annotations

import math
import random
import cv2
import numpy as np

from effects.base import BaseEffect
from utils.math2d import polar
from effects.common import get_effect_center, get_adaptive_radius
from utils.animation import Animator, Ease


class DimensionGateEffect(BaseEffect):
    name = "dimension"

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.color = tuple(self.cfg.get("color", [255, 70, 160]))
        self.secondary = tuple(self.cfg.get("secondary_color", [90, 220, 255]))
        self.radius = float(self.cfg.get("base_radius", 125))
        self.intensity = 0.0
        self.animator = Animator(initial_value=0.0, speed_up=1.6, speed_down=1.2, easing=Ease.linear)

    def on_enter(self):
        pass

    def reset(self):
        self.animator.value = 0.0
        self.intensity = 0.0
        self.radius = float(self.cfg.get("base_radius", 125))

    def update(self, dt, hands, gesture):
        active = len(hands) >= 2 and gesture.stable_name in {"two_open_hands", "dimension"}
        self.intensity = self.animator.update(dt, active)
        if len(hands) >= 2:
            self.radius += (
                get_adaptive_radius(
                    hands,
                    self.radius,
                    multiplier_2hands=0.48,
                    min_2hands=100.0,
                    max_2hands=300.0
                ) - self.radius
            ) * min(1.0, dt * 6)

    def render(self, frame, layer, hands, gesture, t):
        if len(hands) < 2 or self.intensity <= 0.01:
            return
        c = get_effect_center(hands)
        r = self.radius * (0.3 + 0.7 * self.intensity)
        
        # warped rectangular/star gate
        for ring in range(5):
            pts = []
            sides = 8 + ring * 2
            for i in range(sides):
                a = i * math.tau / sides + t * (0.4 + ring * .18)
                noise = math.sin(t * 5 + i * 1.7) * 10 + random.uniform(-5, 5)
                pts.append(polar(c, r * (1 - ring * .095) + noise, a).as_int())
            cv2.polylines(layer, [np.array(pts, np.int32)], True, self.color if ring % 2 == 0 else self.secondary, 1 + ring % 2, cv2.LINE_AA)
            
        for _ in range(18):
            a = random.random() * math.tau
            p1 = polar(c, random.uniform(10, r * .55), a)
            p2 = polar(c, random.uniform(r * .65, r), a + random.uniform(-.5, .5))
            cv2.line(layer, p1.as_int(), p2.as_int(), self.secondary, 1, cv2.LINE_AA)

    def on_exit(self):
        pass

