from __future__ import annotations

import cv2
import numpy as np

from render.compositor import make_layer, add_glow, apply_refraction, draw_text
from render.camera import CameraManager


class RenderPipeline:
    """Orchestrates effects rendering, refraction, bloom blending, and camera adjustments in stages."""
    def __init__(self, config: dict):
        self.cfg = config
        
        # Enable/Disable the pipeline stages completely
        pipeline_cfg = self.cfg.get("pipeline", {})
        self.enabled = bool(pipeline_cfg.get("enabled", True))
        
        # Bloom settings
        bloom_cfg = self.cfg.get("bloom", {})
        self.bloom_enabled = bool(bloom_cfg.get("enabled", True))
        
        # Emissive settings fallback
        self.glow_strength = float(self.cfg.get("glow_strength", 0.85))
        self.bloom_passes = int(self.cfg.get("bloom_passes", 2))
        self.glow_downsample = int(self.cfg.get("glow_downsample", 4))
        
        # Screen shake config
        shake_cfg = self.cfg.get("camera_shake", {})
        self.camera = CameraManager(enabled=bool(shake_cfg.get("enabled", True)))

    def update(self, dt: float):
        self.camera.update(dt)

    def process(
        self,
        frame: np.ndarray,
        hands: list,
        gesture,
        effects: dict,
        active_power: str,
        shockwaves: list,
        enable_shockwave: bool,
        t: float
    ) -> np.ndarray:
        if not self.enabled:
            # Fallback bypass to original rendering sequence
            layer = make_layer(frame)
            for name, effect in effects.items():
                if name == active_power or getattr(effect, "intensity", 0) > 0.02:
                    effect.render(frame, layer, hands, gesture, t)
            if enable_shockwave and shockwaves:
                frame = apply_refraction(frame, shockwaves)
            frame = add_glow(frame, layer, strength=self.glow_strength, passes=self.bloom_passes, downsample_factor=self.glow_downsample)
            return frame

        # Stage 1: Emissive Scene Layer Generation
        layer = make_layer(frame)
        for name, effect in effects.items():
            if name == active_power or getattr(effect, "intensity", 0) > 0.02:
                effect.render(frame, layer, hands, gesture, t)

        # Stage 2: Screen-space Refraction Warping
        if enable_shockwave and shockwaves:
            frame = apply_refraction(frame, shockwaves)

        # Stage 3: Bloom / Emissive Blending
        if self.bloom_enabled:
            frame = add_glow(frame, layer, strength=self.glow_strength, passes=self.bloom_passes, downsample_factor=self.glow_downsample)
        else:
            # Bypass Gaussian blurs if disabled to optimize performance
            frame = cv2.addWeighted(frame, 1.0, layer, 0.9, 0.0)

        # Stage 4: Viewport transformations (Screen Shake)
        frame = self.camera.apply(frame)

        return frame
