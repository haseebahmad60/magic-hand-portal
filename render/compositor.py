from __future__ import annotations

import cv2
import numpy as np


def make_layer(frame):
    return np.zeros_like(frame, dtype=np.uint8)


def add_glow(frame, layer, strength=0.8, passes=2, downsample_factor=4):
    out = frame.copy()  # Create a copy to prevent additive frame corruption

    if downsample_factor <= 1:
        # Full resolution fallback
        for i in range(max(1, passes)):
            k = 17 + i * 18
            if k % 2 == 0:
                k += 1
            blurred = cv2.GaussianBlur(layer, (k, k), 0)
            cv2.addWeighted(out, 1.0, blurred, strength / (i + 1), 0, dst=out)
        cv2.addWeighted(out, 1.0, layer, 0.9, 0, dst=out)
        return out

    h, w = layer.shape[:2]
    small_w = max(1, w // downsample_factor)
    small_h = max(1, h // downsample_factor)

    # Downsample layer to speed up Gaussian Blur significantly
    small_layer = cv2.resize(layer, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    small_glow = np.zeros_like(small_layer)

    for i in range(max(1, passes)):
        # Scale kernel size down proportionally
        k = (17 + i * 18) // downsample_factor
        if k % 2 == 0:
            k += 1
        k = max(3, k)
        
        blurred = cv2.GaussianBlur(small_layer, (k, k), 0)
        cv2.addWeighted(small_glow, 1.0, blurred, strength / (i + 1), 0, dst=small_glow)

    # Upsample back to original size with bilinear interpolation
    glow_upsampled = cv2.resize(small_glow, (w, h), interpolation=cv2.INTER_LINEAR)

    # Blend onto the clean copy
    cv2.addWeighted(out, 1.0, glow_upsampled, 1.0, 0, dst=out)
    cv2.addWeighted(out, 1.0, layer, 0.9, 0, dst=out)
    return out


def draw_text(frame, text, pos, scale=0.65, thickness=1):
    x, y = pos
    # Prevent text from clipping off the top or bottom boundaries of the frame
    y = max(15, min(y, frame.shape[0] - 15))
    cv2.putText(frame, text, (x+2, y+2), cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thickness+3, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (235,245,255), thickness, cv2.LINE_AA)

# Module-level cache: keyed by (h, w) → (base_gx, base_gy, map_x_buf, map_y_buf)
# Allocated once per resolution; reused every frame, eliminating ~30 MB of churn.
_REFRAC_CACHE: dict = {}


def _refrac_buffers(h: int, w: int):
    buf = _REFRAC_CACHE.get((h, w))
    if buf is None:
        gy, gx = np.indices((h, w), dtype=np.float32)
        buf = (gx, gy, np.empty_like(gx), np.empty_like(gy))
        _REFRAC_CACHE[(h, w)] = buf
    return buf


def apply_refraction(frame, shockwaves):
    # Pre-filter: bail before any allocation if nothing visible
    active = [sw for sw in shockwaves if sw.get("amplitude", 0.0) > 0.05]
    if not active:
        return frame
    h, w = frame.shape[:2]
    gx, gy, map_x, map_y = _refrac_buffers(h, w)
    # Reset displacement maps to identity (in-place, no allocation)
    np.copyto(map_x, gx)
    np.copyto(map_y, gy)

    for sw in active:
        cx, cy = sw["center"].x, sw["center"].y
        r = sw["radius"]
        amplitude = sw["amplitude"]
        width = sw["width"]

        dx = gx - cx
        dy = gy - cy
        dist = np.hypot(dx, dy)
        dist_safe = np.where(dist < 1e-4, 1e-4, dist)
        env = np.exp(-((dist - r) / max(1.0, width)) ** 2)
        disp = amplitude * np.sin(dist / 12.0) * env
        map_x += (dx / dist_safe) * disp
        map_y += (dy / dist_safe) * disp

    return cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)

