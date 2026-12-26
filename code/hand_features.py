"""Hand features for the Sign Language Practice Coach (written by Notebook 3).

Input: normalized MediaPipe hand points as saved by Notebook 1, shape (N, 21, 3) or (21, 3):
wrist (point 0) at the origin, scaled so wrist -> middle-finger knuckle (point 9) = 1,
and "Left" hands already mirrored (x negated), so every hand is treated as a right hand.
Image axes: x to the right, y DOWN, z away from the camera (smaller z = closer).

Every feature is one number a person can understand and change, and each belongs to one
Stokoe part (handshape or palm orientation) and to one or two fingers. That link is what
lets an out-of-range number become a message about a specific finger.
"""
import numpy as np

FINGER_POINTS = {"thumb": [1, 2, 3, 4], "index": [5, 6, 7, 8], "middle": [9, 10, 11, 12],
                 "ring": [13, 14, 15, 16], "pinky": [17, 18, 19, 20]}
JOINT_WORDS = {"mcp": "big knuckle", "pip": "middle joint", "dip": "top joint", "ip": "top joint"}

# Tolerance = the smallest difference worth telling a learner about (one "unit" of severity).
TOL = {"bend": 8.0, "spread": 5.0, "thumb_pos": 0.08, "gap": 0.08, "palm_facing": 12.0, "pointing": 12.0}


def _bend(name, finger, joint, a, b, c):
    return dict(name=name, kind="bend", part="handshape", components=(finger,), finger=finger,
                joint=joint, points=(a, b, c), unit="deg", circular=False)


FEATURES = []
FEATURES += [_bend("thumb_mcp_bend", "thumb", "mcp", 1, 2, 3), _bend("thumb_ip_bend", "thumb", "ip", 2, 3, 4)]
for _f, (m, p, d, t) in [("index", (5, 6, 7, 8)), ("middle", (9, 10, 11, 12)),
                         ("ring", (13, 14, 15, 16)), ("pinky", (17, 18, 19, 20))]:
    FEATURES += [_bend(f"{_f}_mcp_bend", _f, "mcp", 0, m, p),
                 _bend(f"{_f}_pip_bend", _f, "pip", m, p, d),
                 _bend(f"{_f}_dip_bend", _f, "dip", p, d, t)]
for a, b in [("index", "middle"), ("middle", "ring"), ("ring", "pinky")]:
    FEATURES.append(dict(name=f"spread_{a}_{b}", kind="spread", part="handshape", components=(a, b),
                         unit="deg", circular=False,
                         msg_low=f"Spread your {a} and {b} fingers further apart",
                         msg_high=f"Bring your {a} and {b} fingers closer together"))
FEATURES += [
    dict(name="thumb_across", kind="thumb_pos", part="handshape", components=("thumb",), unit="hand", circular=False,
         msg_low="Move your thumb further across your palm, toward your pinky",
         msg_high="Move your thumb back toward the index-finger side of your hand"),
    dict(name="thumb_height", kind="thumb_pos", part="handshape", components=("thumb",), unit="hand", circular=False,
         msg_low="Move your thumb tip higher, toward your fingertips",
         msg_high="Move your thumb tip lower, toward your wrist"),
    dict(name="thumb_out", kind="thumb_pos", part="handshape", components=("thumb",), unit="hand", circular=False,
         msg_low="Bring your thumb more in front of your palm and fingers",
         msg_high="Pull your thumb back from the front of your palm, toward the side of your hand"),
    dict(name="thumb_index_gap", kind="gap", part="handshape", components=("thumb", "index"), unit="hand",
         circular=False,
         msg_low="Open a bigger gap between your thumb tip and index fingertip",
         msg_high="Bring your thumb tip and index fingertip closer together"),
    dict(name="palm_facing", kind="palm_facing", part="palm orientation", components=("palm",), unit="deg",
         circular=False,
         msg_low="Turn your palm a little away from the camera",
         msg_high="Turn your palm more toward the camera"),
    dict(name="pointing", kind="pointing", part="palm orientation", components=("palm",), unit="deg", circular=True,
         msg_low="Rotate your hand counter-clockwise (as the camera sees it)",
         msg_high="Rotate your hand clockwise (as the camera sees it)"),
]
for _ft in FEATURES:
    _ft["tol"] = TOL[_ft["kind"]]
    if _ft["kind"] == "bend":
        who = "thumb" if _ft["finger"] == "thumb" else f"{_ft['finger']} finger"
        where = JOINT_WORDS[_ft["joint"]]
        _ft["msg_low"] = f"Bend your {who} more (mostly at the {where})"
        _ft["msg_high"] = f"Straighten your {who} (mostly at the {where})"

FEATURE_NAMES = [f["name"] for f in FEATURES]
FEATURE_INDEX = {n: i for i, n in enumerate(FEATURE_NAMES)}
TOL_ARRAY = np.array([f["tol"] for f in FEATURES])
CIRCULAR_MASK = np.array([f["circular"] for f in FEATURES])


def as_hands(P):
    P = np.asarray(P, dtype=np.float64)
    return P.reshape(-1, 21, 3)


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(n, 1e-9, None)


def _angle_deg(u, v):
    cos = np.sum(_unit(u) * _unit(v), axis=-1)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def palm_frame(P, palm_sign=1.0):
    """Three directions fixed to the hand, so handshape features don't change when the hand turns.
    up: wrist -> middle knuckle.  across: index knuckle -> pinky knuckle (made perpendicular to up).
    normal: out of the palm (palm_sign fixes the direction; Notebook 3 checks it with letter B)."""
    P = as_hands(P)
    up = _unit(P[:, 9] - P[:, 0])
    a = P[:, 17] - P[:, 5]
    across = _unit(a - np.sum(a * up, axis=-1, keepdims=True) * up)
    normal = _unit(np.cross(P[:, 5] - P[:, 0], P[:, 17] - P[:, 0])) * palm_sign
    return up, across, normal


def compute_features(P, palm_sign=1.0):
    """Returns an array (N, len(FEATURES)) in the order of FEATURE_NAMES."""
    P = as_hands(P)
    up, across, normal = palm_frame(P, palm_sign)
    out = np.zeros((len(P), len(FEATURES)))
    for i, f in enumerate(FEATURES):
        k = f["kind"]
        if k == "bend":
            a, b, c = f["points"]
            # 0 deg = the two bones in a straight line; 90 deg = bent at a right angle.
            out[:, i] = 180.0 - _angle_deg(P[:, a] - P[:, b], P[:, c] - P[:, b])
        elif k == "spread":
            fa, fb = (FINGER_POINTS[c] for c in f["components"])
            da, db = P[:, fa[1]] - P[:, fa[0]], P[:, fb[1]] - P[:, fb[0]]
            # use only the part of each bone that lies flat in the palm plane
            da = da - np.sum(da * normal, -1, keepdims=True) * normal
            db = db - np.sum(db * normal, -1, keepdims=True) * normal
            out[:, i] = _angle_deg(da, db)
        elif f["name"] == "thumb_across":
            out[:, i] = np.sum((P[:, 4] - P[:, 5]) * across, -1)
        elif f["name"] == "thumb_height":
            out[:, i] = np.sum((P[:, 4] - P[:, 0]) * up, -1)
        elif f["name"] == "thumb_out":
            out[:, i] = np.sum((P[:, 4] - P[:, 0]) * normal, -1)
        elif k == "gap":
            out[:, i] = np.linalg.norm(P[:, 4] - P[:, 8], axis=-1)
        elif k == "palm_facing":
            # 0 deg = palm faces the camera, 90 = side on, 180 = back of the hand faces the camera
            out[:, i] = _angle_deg(normal, np.broadcast_to([0.0, 0.0, -1.0], normal.shape))
        elif k == "pointing":
            # direction the hand points in the picture: 90 = up, 0 = right, -90 = down (y axis points down)
            out[:, i] = np.degrees(np.arctan2(-up[:, 1], up[:, 0]))
    return out
