"""Synthetic one-part mistakes for testing the feedback (written by Notebook 3).

Take a correct hand (21 x 3 normalized points, Left hands mirrored) and change exactly ONE thing,
so we know which part is wrong. Each change is a rotation of real points, so the hand stays believable,
and it goes in the direction AWAY from the letter's typical shape (never an accidental fix).
"""
import numpy as np
import hand_features as hf
import feedback_rules as fr

MISTAKE_KINDS = ["bend_index", "bend_middle", "bend_ring", "bend_pinky", "thumb", "spread", "palm_turn", "palm_tilt"]
TRUE_COMPONENT = {"bend_index": "index", "bend_middle": "middle", "bend_ring": "ring", "bend_pinky": "pinky",
                  "thumb": "thumb", "spread": "index", "palm_turn": "palm", "palm_tilt": "palm"}
TRUE_PART = {k: ("palm orientation" if v == "palm" else "handshape") for k, v in TRUE_COMPONENT.items()}
DEFAULT_SIZE = {"bend": 40, "thumb": 35, "spread": 20, "palm_turn": 60, "palm_tilt": 40}   # degrees


def rotate_points(p, which, center, axis, deg):
    """Rodrigues rotation of points p[which] around a line through `center` with direction `axis`."""
    p = p.copy()
    a = axis / max(np.linalg.norm(axis), 1e-9)
    t = np.radians(deg)
    v = p[which] - center
    v = v * np.cos(t) + np.cross(a, v) * np.sin(t) + np.outer(v @ a, a) * (1 - np.cos(t))
    p[which] = v + center
    return p


def bend_finger(p, finger, deg, palm_sign=1.0):
    """Positive deg bends toward the palm at the big knuckle AND the middle joint; negative straightens."""
    m, pip, dip, tip = hf.FINGER_POINTS[finger]
    _, across, n = (v[0] for v in hf.palm_frame(p, palm_sign))
    for joint, distal in [(pip, [dip, tip]), (m, [pip, dip, tip])]:
        axis = np.cross(p[distal[0]] - p[joint], n)
        if np.linalg.norm(axis) < 1e-6:
            axis = -across
        p = rotate_points(p, distal, p[joint], axis, deg)
    return p


def _farther(cands, feature, li, model, palm_sign):
    j = hf.FEATURE_INDEX[feature]
    F = hf.compute_features(np.stack(cands), palm_sign)
    dev = fr.deviations(F, np.full(len(cands), li), model)[:, j]
    return cands[int(np.argmax(np.abs(dev)))]


def make_mistake(p, kind, letter, model, palm_sign=1.0, scale=1.0, size=None):
    size = size or DEFAULT_SIZE
    li = model["letters"].index(letter)
    up, across, n = (v[0] for v in hf.palm_frame(p, palm_sign))
    everything = list(range(21))
    if kind.startswith("bend_"):
        finger = kind[5:]
        im, ip = hf.FEATURE_INDEX[f"{finger}_mcp_bend"], hf.FEATURE_INDEX[f"{finger}_pip_bend"]
        typical = (model["center"][li, im] + model["center"][li, ip]) / 2
        d = size["bend"] * scale
        if typical > 45:   # letter has this finger bent -> straighten it, but never past straight
            now = hf.compute_features(p, palm_sign)[0]
            d = -min(d, max(now[im], now[ip]))
        return bend_finger(p, finger, d, palm_sign)
    if kind == "thumb":
        d = size["thumb"] * scale
        return _farther([rotate_points(p, [2, 3, 4], p[1], n, s * d) for s in (1, -1)], "thumb_across", li, model, palm_sign)
    if kind == "spread":
        d = size["spread"] * scale
        return _farther([rotate_points(p, [6, 7, 8], p[5], n, s * d) for s in (1, -1)], "spread_index_middle", li, model, palm_sign)
    if kind == "palm_turn":
        d = size["palm_turn"] * scale
        return _farther([rotate_points(p, everything, p[0], up, s * d) for s in (1, -1)], "palm_facing", li, model, palm_sign)
    if kind == "palm_tilt":
        d = size["palm_tilt"] * scale
        return _farther([rotate_points(p, everything, p[0], np.array([0, 0, 1.0]), s * d) for s in (1, -1)],
                        "pointing", li, model, palm_sign)
    raise ValueError(kind)


def build_mistake_set(P, letters, model, palm_sign=1.0, seed=0, scale=1.0, kinds=None, size=None):
    """One mistake per hand. kinds=None: a random kind per hand; a string: that kind for every hand.
    Returns the changed hands and a list of (kind, component, part)."""
    rng = np.random.default_rng(seed)
    out, meta = [], []
    for p, letter in zip(P, letters):
        kind = kinds if isinstance(kinds, str) else MISTAKE_KINDS[rng.integers(len(MISTAKE_KINDS))]
        out.append(make_mistake(p, kind, letter, model, palm_sign, scale, size))
        meta.append((kind, TRUE_COMPONENT[kind], TRUE_PART[kind]))
    return np.stack(out), meta
