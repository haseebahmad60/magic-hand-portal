from __future__ import annotations

import math
import random
import cv2
import numpy as np

from effects.base import BaseEffect
from effects.particles import ParticleSystem
from utils.math2d import polar, Point
from effects.common import get_effect_center, get_adaptive_radius
from utils.animation import Animator, Ease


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
        self.animator = Animator(initial_value=0.0, speed_up=2.5, speed_down=1.8, easing=Ease.linear)
        self.phase = 0.0
        self.spawn_burst_flag = False
        self.last_center: Point | None = None
        
        # 6-8 Orbiting glyphs with slight speed variations
        self.glyphs = []
        num_glyphs = 8
        for i in range(num_glyphs):
            self.glyphs.append({
                "angle_offset": i * math.tau / num_glyphs,
                "speed_factor": random.uniform(0.95, 1.05)
            })

    def on_enter(self):
        self.spawn_burst_flag = True
        self.last_center = None

    def on_exit(self):
        self.spawn_burst_flag = False
        self.last_center = None

    def reset(self):
        self.particles.clear()
        self.spawn_burst_flag = False
        self.animator.value = 0.0
        self.intensity = 0.0
        self.phase = 0.0
        self.radius = float(self.cfg.get("base_radius", 105))
        self.target_radius = self.radius
        self.last_center = None

    def update(self, dt, hands, gesture):
        active = bool(hands) and gesture.stable_name in {"portal", "open_palm"}
        # Summon (upwards over 400ms) or Collapse (downwards over 550ms) via Animator
        self.intensity = self.animator.update(dt, active)
        self.phase += dt

        hand_vel_x, hand_vel_y = 0.0, 0.0
        center = None

        if hands:
            center = get_effect_center(hands)
            if self.last_center is not None:
                hand_vel_x = (center.x - self.last_center.x) / max(1e-5, dt)
                hand_vel_y = (center.y - self.last_center.y) / max(1e-5, dt)
            self.last_center = center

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
            
            # Ignite particles once the summoning portal expands past 30% scale
            if self.intensity > 0.30:
                if self.spawn_burst_flag:
                    self.particles.spawn_burst(center, self.color, 20, speed=100, hand_vel=(hand_vel_x, hand_vel_y))
                    self.spawn_burst_flag = False
                
                # Sparks inherit 40% of hand velocity
                self.particles.spawn_ring(
                    center,
                    self.radius * self.intensity,
                    self.color,
                    int(3 + 8 * self.intensity),
                    speed=70 + 70 * self.intensity,
                    hand_vel=(hand_vel_x, hand_vel_y)
                )
        else:
            self.last_center = None

        # Swirl vortex when active, pull particles inward when collapsing (negative vortex)
        vortex_str = 240.0 if active else -450.0
        self.particles.update(dt, hands, vortex_center=center, vortex_strength=vortex_str)

    def render(self, frame, layer, hands, gesture, t):
        if not hands or self.intensity <= 0.01:
            self.particles.render(layer)
            return

        c = get_effect_center(hands)
        inten = self.intensity
        
        # Subtle 3-6% breathing scale, organic position wobble of +/-2 pixels
        wobble_x = c.x + math.sin(t * 8) * 2
        wobble_y = c.y + math.cos(t * 7) * 2
        c_wobbled = Point(wobble_x, wobble_y)
        
        # Expand out from center during summon
        r = self.radius * inten * (0.95 + 0.04 * math.sin(t * 3.5))
        
        color = tuple(int(v * inten) for v in self.color)
        sec = tuple(int(v * inten) for v in self.secondary)
        center_int = c_wobbled.as_int()

        # 1. Concentric Breathing Rings with Rotating Personalities
        # Ring 1 (Outer): Slow clockwise, thicker line
        r1 = int(r * 1.05)
        start1 = int((t * 50) % 360)
        cv2.ellipse(layer, center_int, (r1, r1), 0, start1, start1 + 250, color, max(1, int(3 * inten)), cv2.LINE_AA)

        # Ring 2 (Middle): Medium counter-clockwise
        r2 = int(r * 0.82)
        start2 = int((-t * 90) % 360)
        cv2.ellipse(layer, center_int, (r2, r2), 0, start2, start2 + 230, sec, max(1, int(2 * inten)), cv2.LINE_AA)

        # Ring 3 (Inner): Fast clockwise, thin line
        r3 = int(r * 0.55)
        start3 = int((t * 160) % 360)
        cv2.ellipse(layer, center_int, (r3, r3), 0, start3, start3 + 280, color, 1, cv2.LINE_AA)

        # 2. Orbiting Glyph Nodes (6-8 maximum, slight speed imperfections)
        for i, glyph in enumerate(self.glyphs):
            # Orbiting angle with speed factor and base offset
            g_a = t * 1.4 * glyph["speed_factor"] + glyph["angle_offset"]
            g_pos = polar(c_wobbled, r1, g_a)
            
            # Alternate drawing tiny triangles or double-dots
            if i % 2 == 0:
                # Draw a small 4px triangle
                pts = np.array([
                    polar(g_pos, 4, g_a).as_int(),
                    polar(g_pos, 3, g_a + 2.3).as_int(),
                    polar(g_pos, 3, g_a - 2.3).as_int()
                ], np.int32)
                cv2.polylines(layer, [pts], True, sec, 1, cv2.LINE_AA)
            else:
                # Draw a small glyph dot
                cv2.circle(layer, g_pos.as_int(), 2, color, -1, cv2.LINE_AA)

        # 3. Central Electric Core Arcs (flickering: active 80ms, inactive 120ms)
        cycle_time = int(t * 1000) % 200
        if cycle_time < 80 and r > 10:
            for _ in range(random.randint(1, 2)):
                a = random.random() * math.tau
                p1 = c_wobbled
                # Endpoint on inner ring
                p2 = polar(c_wobbled, r * 0.55, a)
                # Quick 3-segment jagged line
                mid1 = polar(c_wobbled, r * 0.2, a + random.uniform(-0.4, 0.4))
                mid2 = polar(c_wobbled, r * 0.4, a + random.uniform(-0.4, 0.4))
                cv2.polylines(layer, [np.array([p1.as_int(), mid1.as_int(), mid2.as_int(), p2.as_int()], np.int32)], False, sec, 1, cv2.LINE_AA)

        self.particles.render(layer)

