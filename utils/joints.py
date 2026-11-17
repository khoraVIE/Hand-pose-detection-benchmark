"""Joint-layout mappings from dataset hand labels onto the canonical MANO-21 order (pose_format.py).

A new dataset whose hands are not already MANO-21 adds its mapping here and calls it from its
`load_ground_truth`; a joint the source does not track becomes NaN.
"""

import numpy as np

from pose_format import HAND_JOINT_NAMES

# EgoDex (ARKit, 25 joints per hand): wrist, then each finger from the palm out. The thumb has no metacarpal joint
# in ARKit, and the other fingers' metacarpals have no MANO counterpart.
EGODEX_25 = ["Hand"] + [
    f"{finger}{part}"
    for finger, parts in [
        ("Thumb", ["Knuckle", "IntermediateBase", "IntermediateTip", "Tip"]),
        ("IndexFinger", ["Metacarpal", "Knuckle", "IntermediateBase", "IntermediateTip", "Tip"]),
        ("MiddleFinger", ["Metacarpal", "Knuckle", "IntermediateBase", "IntermediateTip", "Tip"]),
        ("RingFinger", ["Metacarpal", "Knuckle", "IntermediateBase", "IntermediateTip", "Tip"]),
        ("LittleFinger", ["Metacarpal", "Knuckle", "IntermediateBase", "IntermediateTip", "Tip"]),
    ]
    for part in parts
]
_EGODEX_TO_MANO = {
    "wrist": "Hand",
    "thumb_cmc": "ThumbKnuckle",
    "thumb_mcp": "ThumbIntermediateBase",
    "thumb_ip": "ThumbIntermediateTip",
    "thumb_tip": "ThumbTip",
}
for _finger, _arkit in (
    ("index", "IndexFinger"),
    ("middle", "MiddleFinger"),
    ("ring", "RingFinger"),
    ("pinky", "LittleFinger"),
):
    _EGODEX_TO_MANO.update(
        {
            f"{_finger}_mcp": f"{_arkit}Knuckle",
            f"{_finger}_pip": f"{_arkit}IntermediateBase",
            f"{_finger}_dip": f"{_arkit}IntermediateTip",
            f"{_finger}_tip": f"{_arkit}Tip",
        }
    )
EGODEX_INDEX = np.array([EGODEX_25.index(_EGODEX_TO_MANO[n]) for n in HAND_JOINT_NAMES])

# Project Aria MPS hand tracking (21 landmarks, projectaria_tools HandLandmark order). The thumb has no CMC
# landmark, so that canonical joint is NaN.
ARIA_MPS_NAMES = [
    "THUMB_FINGERTIP", "INDEX_FINGERTIP", "MIDDLE_FINGERTIP", "RING_FINGERTIP", "PINKY_FINGERTIP",
    "WRIST", "THUMB_INTERMEDIATE", "THUMB_DISTAL",
    "INDEX_PROXIMAL", "INDEX_INTERMEDIATE", "INDEX_DISTAL",
    "MIDDLE_PROXIMAL", "MIDDLE_INTERMEDIATE", "MIDDLE_DISTAL",
    "RING_PROXIMAL", "RING_INTERMEDIATE", "RING_DISTAL",
    "PINKY_PROXIMAL", "PINKY_INTERMEDIATE", "PINKY_DISTAL",
    "PALM_CENTER",
]  # fmt: skip
_ARIA_TO_MANO: dict[str, str | None] = {
    "wrist": "WRIST",
    "thumb_cmc": None,
    "thumb_mcp": "THUMB_INTERMEDIATE",
    "thumb_ip": "THUMB_DISTAL",
    "thumb_tip": "THUMB_FINGERTIP",
}
for _finger in ("index", "middle", "ring", "pinky"):
    _u = _finger.upper()
    _ARIA_TO_MANO.update(
        {
            f"{_finger}_mcp": f"{_u}_PROXIMAL",
            f"{_finger}_pip": f"{_u}_INTERMEDIATE",
            f"{_finger}_dip": f"{_u}_DISTAL",
            f"{_finger}_tip": f"{_u}_FINGERTIP",
        }
    )
ARIA_INDEX = np.array(
    [-1 if (aria := _ARIA_TO_MANO[n]) is None else ARIA_MPS_NAMES.index(aria) for n in HAND_JOINT_NAMES]
)


def egodex_to_mano21(joints25: np.ndarray) -> np.ndarray:
    """Input: (T, 25, 3) EgoDex ARKit joints. Output: (T, 21, 3) in canonical order."""
    return np.asarray(joints25)[:, EGODEX_INDEX]


def aria_to_mano21(joints21: np.ndarray) -> np.ndarray:
    """Input: (T, 21, 3) Aria MPS landmarks. Output: (T, 21, 3) canonical order, thumb_cmc = NaN."""
    j = np.asarray(joints21, dtype=np.float64)
    out = np.full((j.shape[0], 21, 3), np.nan)
    ok = ARIA_INDEX >= 0
    out[:, ok] = j[:, ARIA_INDEX[ok]]
    return out
