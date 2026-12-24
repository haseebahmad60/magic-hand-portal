"""Hand landmarks built from numbers, for tests and the demo (no webcam)."""
from utils.math2d import Point
from vision.hand_tracker import HandData

FINGERS = {"index": -0.35, "middle": 0.0, "ring": 0.32, "pinky": 0.62}
ALL = ("thumb", *FINGERS)


def make_hand(x, y, scale=60, extended=ALL, label="Right"):
    """Build a hand with its wrist at (x, y) and the named fingers extended."""
    points = [(0, 0), (-0.35, -0.25), (-0.6, -0.5)]
    if "thumb" in extended:
        points += [(-0.8, -0.75), (-1.0, -1.0)]
    else:
        points += [(-0.35, -0.7), (-0.1, -0.7)]
    for name, fx in FINGERS.items():
        if name in extended:
            points += [(fx, -1), (fx * 1.1, -1.45), (fx * 1.15, -1.75), (fx * 1.2, -2)]
        else:
            points += [(fx, -1), (fx, -1.3), (fx, -1.05), (fx, -0.8)]
    side = -1 if label == "Left" else 1
    landmarks = [Point(x + side * px * scale, y + py * scale) for px, py in points]
    return HandData(label, 1.0, landmarks, [0.0] * 21)
