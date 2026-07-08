from __future__ import annotations

import random
import math
import cv2

from effects.base import BaseEffect
from utils.math2d import Point, distance, normalized
from effects.particles import ParticleSystem
from utils.animation import Animator, Ease


class LightningEffect(BaseEffect):
    name = "lightning"

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.color = tuple(self.cfg.get("color", [255, 230, 80]))
        self.secondary = tuple(self.cfg.get("secondary_color", [255, 255, 255]))
        self.trail: list[Point] = []
        self.intensity = 0.0
        self.animator = Animator(initial_value=0.0, speed_up=2.5, speed_down=2.0, easing=Ease.linear)
        self.particles = ParticleSystem(gravity=25.0)  # Gravity pulls sparks down like real electricity

    def on_enter(self):
        pass

    def reset(self):
        self.trail.clear()
        self.particles.clear()
        self.animator.value = 0.0
        self.intensity = 0.0

    def update(self, dt, hands, gesture):
        active = bool(hands) and gesture.stable_name in {"point", "lightning"}
        self.intensity = self.animator.update(dt, active)
        if active and hands:
            tip = hands[0].index_tip
            self.trail.append(tip)
            self.trail = self.trail[-36:]
            
            # Spawn crackling electrical sparks at the tip
            if random.random() < 0.7:
                self.particles.spawn_ring(tip, 2.0, self.color, count=random.randint(1, 2), speed=60.0)
        elif self.trail:
            keep = len(self.trail) - int(90 * dt)
            self.trail = self.trail[-keep:] if keep > 0 else []

        self.particles.update(dt, hands)

    def _jagged(self, a: Point, b: Point, steps=8):
        pts = [a]
        dx, dy = b.x - a.x, b.y - a.y
        nx, ny = normalized(-dy, dx)
        for i in range(1, steps):
            t = i / steps
            off = random.uniform(-14, 14) * (1 - abs(0.5 - t))
            pts.append(Point(a.x + dx * t + nx * off, a.y + dy * t + ny * off))
        pts.append(b)
        return pts

    def _draw_bolt(self, layer, start: Point, end: Point, steps: int, thickness: int, color, branch_prob=0.32, depth=0):
        if depth > 2 or thickness < 1:
            return
        
        pts = self._jagged(start, end, steps)
        # Draw the segments of this branch
        for i in range(len(pts) - 1):
            p_from, p_to = pts[i], pts[i+1]
            cv2.line(layer, p_from.as_int(), p_to.as_int(), color, thickness, cv2.LINE_AA)
            
            # Branching probability check
            if depth < 2 and random.random() < branch_prob:
                dx = p_to.x - p_from.x
                dy = p_to.y - p_from.y
                length = math.hypot(dx, dy)
                if length > 10.0:
                    # Deviate angle from main flow direction
                    angle = math.atan2(dy, dx) + random.uniform(-0.55, 0.55)
                    branch_len = length * random.uniform(0.35, 0.75)
                    branch_end = Point(p_to.x + math.cos(angle) * branch_len, p_to.y + math.sin(angle) * branch_len)
                    
                    self._draw_bolt(
                        layer,
                        p_to,
                        branch_end,
                        steps=max(3, steps // 2),
                        thickness=max(1, thickness - 1),
                        color=color,
                        branch_prob=branch_prob * 0.45,
                        depth=depth + 1
                    )

    def render(self, frame, layer, hands, gesture, t):
        if self.intensity <= 0.01:
            self.particles.render(layer)
            return

        # 1. Render the fading energy trail
        pts = self.trail
        for i in range(1, len(pts)):
            alpha = i / len(pts)
            col = tuple(int(v * alpha * self.intensity) for v in self.color)
            cv2.line(layer, pts[i - 1].as_int(), pts[i].as_int(), col, max(1, int(4 * alpha)), cv2.LINE_AA)

        # 2. Render branching bolts and impact flashes
        if hands and gesture.stable_name in {"point", "lightning"}:
            tip = hands[0].index_tip
            
            # Emit 3-4 main branches (clean, not visually busy)
            num_bolts = int(self.cfg.get("bolts", 4))
            for _ in range(num_bolts):
                end = Point(tip.x + random.uniform(-220, 220), tip.y + random.uniform(-180, 180))
                
                # Draw main trunk with branching capability
                col = self.secondary if random.random() < 0.25 else self.color
                self._draw_bolt(layer, tip, end, steps=random.randint(6, 9), thickness=2, color=col)
                
                # Strike endpoint impact flash
                cv2.circle(layer, end.as_int(), random.randint(2, 5), self.secondary, -1, cv2.LINE_AA)
            
            # Fingertip origin source glow
            cv2.circle(layer, tip.as_int(), random.randint(5, 9), self.secondary, -1, cv2.LINE_AA)

        # 3. Render sparks
        self.particles.render(layer)

