import numpy as np
import pytest

from app import load_cfg
from effects.chakra import ChakraOrbEffect
from effects.dimension import DimensionGateEffect
from effects.frost_shield import FrostShieldEffect
from effects.lightning import LightningEffect
from effects.portal import PortalEffect
from effects.shield import ShieldEffect
from effects.slash import SlashEffect
from gestures.gesture_engine import GestureEngine
from render.compositor import add_glow, apply_refraction, make_layer
from tools.synthetic_hands import ALL, make_hand
from utils.math2d import Point

EFFECTS = [
    ("portal", PortalEffect, ALL),
    ("chakra", ChakraOrbEffect, ()),
    ("lightning", LightningEffect, ("index",)),
    ("frost", FrostShieldEffect, ("index", "middle")),
    ("slash", SlashEffect, ("index", "middle", "ring", "pinky")),
    ("shield", ShieldEffect, "two fists"),
    ("dimension", DimensionGateEffect, None),
]


@pytest.mark.parametrize(("name", "effect_class", "fingers"), EFFECTS)
def test_effect_draws_and_survives_losing_the_hand(name, effect_class, fingers):
    effect = effect_class(load_cfg()["powers"][name])
    engine = GestureEngine()
    frame = np.zeros((360, 640, 3), np.uint8)
    drawn = 0
    effect.on_enter()
    for step in range(20):
        x = 150 + step * 15
        if fingers in (None, "two fists"):
            pose = ALL if fingers is None else ()
            hands = [
                make_hand(x, 250, extended=pose),
                make_hand(x + 200, 250, extended=pose, label="Left"),
            ]
        else:
            hands = [make_hand(x, 250, extended=fingers)]
        gesture = engine.classify(hands)
        effect.update(1 / 30, hands, gesture)
        layer = make_layer(frame)
        effect.render(frame, layer, hands, gesture, step / 30)
        drawn = max(drawn, int(layer.max()))
    assert drawn > 0

    gesture = engine.classify([])
    effect.update(1 / 30, [], gesture)
    effect.render(frame, make_layer(frame), [], gesture, 1.0)
    effect.reset()


def test_glow_leaves_the_input_frame_alone():
    frame = np.zeros((90, 160, 3), np.uint8)
    layer = make_layer(frame)
    layer[40:50, 70:90] = 255
    result = add_glow(frame, layer)
    assert result.shape == frame.shape
    assert result.max() > 0
    assert frame.max() == 0


def test_refraction_without_visible_waves_returns_the_frame():
    frame = np.zeros((90, 160, 3), np.uint8)
    wave = {"center": Point(80, 45), "radius": 10, "width": 5, "amplitude": 0.0}
    assert apply_refraction(frame, [wave]) is frame
