from __future__ import annotations

import math
import cv2
import numpy as np

from effects.base import BaseEffect
from utils.math2d import polar
from effects.common import get_effect_center, get_adaptive_radius
from utils.animation import Animator, Ease


class ShieldEffect(BaseEffect):
    name = "shield"

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.color = tuple(self.cfg.get("color", [120, 255, 210]))
        self.secondary = tuple(self.cfg.get("secondary_color", [40, 120, 255]))
        self.radius = float(self.cfg.get("base_radius", 145))
        self.intensity = 0.0
        self.animator = Animator(initial_value=0.0, speed_up=1.9, speed_down=1.5, easing=Ease.linear)

    def on_enter(self):
        pass

    def reset(self):
        self.animator.value = 0.0
        self.intensity = 0.0
        self.radius = float(self.cfg.get("base_radius", 145))

    def update(self, dt, hands, gesture):
        # Activate whenever two hands are present and it's not an exclusive Dimension gesture.
        # choose_auto_power routes all non-two_open_hands two-hand poses here, so we must match.
        active = (len(hands) >= 2
                  and gesture.stable_name not in {"two_open_hands", "none"})
        self.intensity = self.animator.update(dt, active)
        if len(hands) >= 2:
            self.radius += (
                get_adaptive_radius(
                    hands,
                    self.radius,
                    multiplier_2hands=0.55,
                    min_2hands=120.0,
                    max_2hands=340.0
                ) - self.radius
            ) * min(1.0, dt * 7)

    def render(self, frame, layer, hands, gesture, t):
        if len(hands) < 2 or self.intensity <= 0.01:
            return
        c = get_effect_center(hands)
        r = int(self.radius * (0.4 + 0.6 * self.intensity))
        for k in range(3):
            cv2.ellipse(layer, c.as_int(), (r, int(r * 0.62)), k * 60 + t * 50, 0, 360, self.color if k % 2 == 0 else self.secondary, 2, cv2.LINE_AA)
        
        # hex grid
        for i in range(6):
            pts = [polar(c, r * (0.45 + 0.16 * j), i * math.tau / 6 + t * .5).as_int() for j in range(1, 4)]
            for p in pts:
                cv2.circle(layer, p, 4, self.secondary, -1, cv2.LINE_AA)
                
        hexpts = [polar(c, r, t * 0.6 + i * math.tau / 6).as_int() for i in range(6)]
        cv2.polylines(layer, [np.array(hexpts, np.int32)], True, self.color, 3, cv2.LINE_AA)

    def on_exit(self):
        pass

