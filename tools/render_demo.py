"""Render docs/demo.gif with the real gesture engine and effects.

Hands are synthetic, so no webcam is needed:

    python -m tools.render_demo
"""
import math
import random

import cv2
import numpy as np
from PIL import Image

from app import ROOT, choose_auto_power, hand_skeleton, load_cfg
from effects.chakra import ChakraOrbEffect
from effects.dimension import DimensionGateEffect
from effects.frost_shield import FrostShieldEffect
from effects.lightning import LightningEffect
from effects.portal import PortalEffect
from gestures.gesture_engine import GestureEngine
from render.compositor import add_glow, draw_text, make_layer
from tools.synthetic_hands import ALL, make_hand

WIDTH, HEIGHT, FPS = 960, 540, 12
OUTPUT_SIZE = (640, 360)
SCENE_FRAMES = 22
SCENES = [
    ("Open palm: portal", ALL),
    ("Fist or pinch: energy orb", ()),
    ("Point: lightning", ("index",)),
    ("Two fingers: frost shield", ("index", "middle")),
    ("Two open palms: dimension gate", None),
]


def scene_hands(fingers, t):
    x = WIDTH / 2 + 60 * math.sin(t * 1.5)
    y = HEIGHT / 2 + 85
    if fingers is None:
        return [make_hand(x - 170, y, label="Right"), make_hand(x + 170, y, label="Left")]
    return [make_hand(x, y, extended=fingers)]


def render_frames():
    random.seed(7)
    np.random.seed(7)
    powers = load_cfg()["powers"]
    effects = {
        "portal": PortalEffect(powers["portal"]),
        "chakra": ChakraOrbEffect(powers["chakra"]),
        "lightning": LightningEffect(powers["lightning"]),
        "frost": FrostShieldEffect(powers["frost"]),
        "dimension": DimensionGateEffect(powers["dimension"]),
    }
    dt, t = 1 / FPS, 0.0
    for caption, fingers in SCENES:
        engine = GestureEngine()
        active = None
        for effect in effects.values():
            effect.reset()
        for index in range(SCENE_FRAMES + 6):
            t += dt
            hands = scene_hands(fingers, t)
            gesture = engine.classify(hands)
            power = choose_auto_power(gesture.stable_name, len(hands))
            if power != active and power in effects:
                active = power
                effects[active].on_enter()
            if active is None:
                continue
            effects[active].update(dt, hands, gesture)
            if index < 6:  # let the effect fade in before showing it
                continue
            frame = np.full((HEIGHT, WIDTH, 3), (30, 22, 18), np.uint8)
            layer = make_layer(frame)
            effects[active].render(frame, layer, hands, gesture, t)
            frame = add_glow(frame, layer)
            hand_skeleton(frame, hands)
            draw_text(frame, caption, (24, 44), 1.0, 2)
            yield frame


def main():
    images = [
        Image.fromarray(cv2.cvtColor(cv2.resize(f, OUTPUT_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)).quantize(96)
        for f in render_frames()
    ]
    output = ROOT / "docs" / "demo.gif"
    output.parent.mkdir(exist_ok=True)
    images[0].save(output, save_all=True, append_images=images[1:], duration=round(1000 / FPS), loop=0, optimize=True)
    print(f"Wrote {output} ({output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
