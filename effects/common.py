from __future__ import annotations

from vision.hand_tracker import HandData
from utils.math2d import Point, midpoint, distance


def get_effect_center(hands: list[HandData]) -> Point:
    """
    Computes the visual center of an effect.
    For two hands, it's the midpoint between them.
    For a single hand, it's the center of the palm.
    """
    if not hands:
        return Point(0.0, 0.0)
    if len(hands) >= 2:
        return midpoint([hands[0].palm_center, hands[1].palm_center])
    return hands[0].palm_center


def get_adaptive_radius(
    hands: list[HandData],
    base_radius: float,
    multiplier_2hands: float = 0.5,
    min_2hands: float = 100.0,
    max_2hands: float = 300.0,
    ref_1hand: float = 90.0,
    min_1hand_scale: float = 0.8,
    max_1hand_scale: float = 1.3,
) -> float:
    """
    Calculates an adaptive radius based on hand sizing or hand-to-hand distance.
    """
    if not hands:
        return base_radius
    if len(hands) >= 2:
        dist = distance(hands[0].palm_center, hands[1].palm_center)
        return max(min_2hands, min(max_2hands, dist * multiplier_2hands))
    else:
        scale = hands[0].palm_size / ref_1hand
        return base_radius * max(min_1hand_scale, min(max_1hand_scale, scale))
