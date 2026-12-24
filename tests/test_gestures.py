import pytest

from app import choose_auto_power
from gestures.gesture_engine import GestureEngine
from tools.synthetic_hands import ALL, make_hand


@pytest.mark.parametrize(
    ("fingers", "gestures", "power"),
    [
        (ALL, {"open_palm"}, "portal"),
        ((), {"fist", "pinch"}, "chakra"),
        (("index",), {"point"}, "lightning"),
        (("index", "middle"), {"two_fingers"}, "frost"),
        (("index", "middle", "ring", "pinky"), {"slash"}, "slash"),
    ],
)
@pytest.mark.parametrize("scale", [40, 120])
def test_one_hand_gestures(fingers, gestures, power, scale):
    result = GestureEngine().classify([make_hand(300, 300, scale, fingers)])
    assert result.name in gestures
    assert choose_auto_power(result.name, 1) == power


def test_two_open_hands_open_the_gate():
    hands = [make_hand(200, 300), make_hand(600, 300, label="Left")]
    result = GestureEngine().classify(hands)
    assert result.name == "two_open_hands"
    assert choose_auto_power(result.name, 2) == "dimension"


def test_one_noisy_frame_does_not_switch_the_gesture():
    engine = GestureEngine(stability_frames=4)
    palm, fist = make_hand(300, 300), make_hand(300, 300, extended=())
    for _ in range(6):
        engine.classify([palm])
    assert engine.classify([fist]).stable_name == "open_palm"


def test_no_hands():
    assert GestureEngine().classify([]).name == "none"
