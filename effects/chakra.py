from __future__ import annotations

import math
import random
import cv2

from effects.base import BaseEffect
from effects.particles import ParticleSystem
from utils.math2d import polar
from effects.common import get_effect_center, get_adaptive_radius
from utils.animation import Animator, Ease


class ChakraOrbEffect(BaseEffect):
    name = "chakra"

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.radius = float(self.cfg.get("base_radius", 70))
        self.color = tuple(self.cfg.get("color", [255, 120, 60]))
        self.secondary = tuple(self.cfg.get("secondary_color", [255, 255, 255]))
        self.intensity = 0.0
        self.animator = Animator(initial_value=0.0, speed_up=2.0, speed_down=1.5, easing=Ease.linear)
        self.particles = ParticleSystem(gravity=0.0)
        self.spawn_burst_flag = False

    def on_enter(self):
        self.spawn_burst_flag = True

    def on_exit(self):
        self.spawn_burst_flag = False

    def reset(self):
        self.particles.clear()
        self.spawn_burst_flag = False
        self.animator.value = 0.0
        self.intensity = 0.0

    def update(self, dt, hands, gesture):
        active = bool(hands) and gesture.stable_name in {"chakra", "pinch", "fist", "two_hand_focus"}
        self.intensity = self.animator.update(dt, active)
        
        if hands and self.intensity > 0.1:
            c = get_effect_center(hands)
            if self.spawn_burst_flag:
                self.particles.spawn_burst(c, self.color, 25, speed=140)
                self.spawn_burst_flag = False
            self.particles.spawn_burst(c, self.color, int(5 + self.intensity * 14), speed=90)
            
        self.particles.update(dt, hands)

    def render(self, frame, layer, hands, gesture, t):
        if not hands or self.intensity <= 0.01:
            self.particles.render(layer)
            return

        c = get_effect_center(hands)
        base_r = get_adaptive_radius(
            hands,
            self.radius,
            ref_1hand=90.0,
            min_1hand_scale=0.75,
            max_1hand_scale=1.3
        )
        r = int(base_r * (0.7 + self.intensity * 0.5))

        for rr in range(r, 0, -12):
            alpha = rr / max(1, r)
            col = tuple(int(v * self.intensity * alpha) for v in self.color)
            cv2.circle(layer, c.as_int(), rr, col, 2, cv2.LINE_AA)

        for k in range(18):
            a = t * 7 + k * math.tau / 18
            p1 = polar(c, r * 0.15, a + math.sin(t * 4 + k) * 0.5)
            p2 = polar(c, r * 1.05, a)
            cv2.line(layer, p1.as_int(), p2.as_int(), self.secondary, 1, cv2.LINE_AA)

        self.particles.render(layer)

