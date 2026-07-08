from __future__ import annotations

import math
import random
import cv2
import numpy as np

from effects.base import BaseEffect
from effects.particles import ParticleSystem
from utils.math2d import polar, Point, safe_radius
from effects.common import get_effect_center, get_adaptive_radius
from utils.animation import Animator, Ease


class FrostShieldEffect(BaseEffect):
    name = "frost"

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.radius = float(self.cfg.get("base_radius", 95))
        self.target_radius = self.radius
        self.color = tuple(self.cfg.get("color", [255, 225, 140]))
        self.secondary = tuple(self.cfg.get("secondary_color", [255, 255, 255]))
        self.particles = ParticleSystem(gravity=22.0)
        self.intensity = 0.0
        self.animator = Animator(initial_value=0.0, speed_up=1.0, speed_down=1.8, easing=Ease.linear)
        self.phase = 0.0
        self.spawn_burst_flag = False

    def on_enter(self):
        # Trigger a burst flag to spawn particles on the first update loop with hands
        self.spawn_burst_flag = True

    def on_exit(self):
        self.spawn_burst_flag = False

    def reset(self):
        self.particles.clear()
        self.spawn_burst_flag = False
        self.animator.value = 0.0
        self.intensity = 0.0
        self.phase = 0.0
        self.radius = float(self.cfg.get("base_radius", 95))
        self.target_radius = self.radius

    def update(self, dt, hands, gesture):
        active = bool(hands) and gesture.stable_name in {"two_fingers", "frost"}
        self.intensity = self.animator.update(dt, active)
        self.phase += dt

        if hands:
            self.target_radius = get_adaptive_radius(
                hands,
                self.cfg.get("base_radius", 95),
                ref_1hand=90.0,
                min_1hand_scale=0.8,
                max_1hand_scale=1.3
            )
            self.radius += (self.target_radius - self.radius) * min(1.0, dt * 8)
            
            if self.intensity > 0.15:
                center = get_effect_center(hands)
                # If we just entered, emit a burst of ice shards
                if self.spawn_burst_flag:
                    self.particles.spawn_burst(center, self.color, 25, speed=130)
                    self.spawn_burst_flag = False
                # Spawn falling snow particles
                self.particles.spawn_snow(center, self.radius, self.color, int(1 + 3 * self.intensity))
                
        self.particles.update(dt, hands)

    def render(self, frame, layer, hands, gesture, t):
        # Always render active or decaying particles
        self.particles.render(layer)
        
        if not hands or self.intensity <= 0.01:
            return

        c = get_effect_center(hands)
        inten = self.intensity
        r = self.radius * (0.4 + 0.6 * inten) * (0.95 + 0.05 * math.sin(t * 3))
        color = tuple(int(v * inten) for v in self.color)
        sec = tuple(int(v * inten) for v in self.secondary)
        
        # 1. Draw a translucent filled ice disk background
        cv2.circle(layer, c.as_int(), safe_radius(r * 0.85), tuple(int(v * 0.15 * inten) for v in self.color), -1, cv2.LINE_AA)

        # 2. Concentric rotating hexagons
        # Outer Hexagon
        hex_pts = []
        for i in range(6):
            a = -t * 0.7 + i * math.tau / 6
            hex_pts.append(polar(c, r * 1.05, a).as_int())
        cv2.polylines(layer, [np.array(hex_pts, np.int32)], True, color, 2, cv2.LINE_AA)

        # Inner Hexagon
        hex_pts2 = []
        for i in range(6):
            a = t * 0.5 + i * math.tau / 6 + math.pi / 6
            hex_pts2.append(polar(c, r * 0.75, a).as_int())
        cv2.polylines(layer, [np.array(hex_pts2, np.int32)], True, sec, 1, cv2.LINE_AA)

        # 3. Rotating detailed 6-pointed snowflake
        for i in range(6):
            a = t * 0.4 + i * math.tau / 6
            p_tip = polar(c, r * 0.9, a)
            cv2.line(layer, c.as_int(), p_tip.as_int(), color, 2, cv2.LINE_AA)

            # Draw V-spikes along the arms for a crystalline snowflake appearance
            for dist_ratio in [0.35, 0.65]:
                arm_r = r * dist_ratio
                pa = polar(c, arm_r, a)
                va1 = polar(pa, r * 0.12, a + math.pi * 0.75)
                va2 = polar(pa, r * 0.12, a - math.pi * 0.75)
                cv2.line(layer, pa.as_int(), va1.as_int(), sec, 1, cv2.LINE_AA)
                cv2.line(layer, pa.as_int(), va2.as_int(), sec, 1, cv2.LINE_AA)

