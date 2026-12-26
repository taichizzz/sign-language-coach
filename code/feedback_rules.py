"""Letter models, mistake scores and messages for the Sign Language Practice Coach (written by Notebook 3).

Diagnosis is a separate task from recognition: the learner says which letter they MEANT,
and the hand is compared only with correct examples of that letter. The classifier is not used.

Version 2 (2026-12-15). For each letter and feature:
  median          = the typical value
  typical spread  = 1.4826 x median absolute deviation (a robust standard deviation), never below a floor
  z               = (value - median) / typical spread   ("how many typical deviations away")
A hand gets one mistake score per letter (see SCORE_METHODS). It counts as a mistake when the score is
above that LETTER's own threshold, set on validation hands so about 5% of correct hands are flagged.
The messages come from the features that add most to the score.
"""
import numpy as np
import hand_features as hf

MOTION_LETTERS = {"J", "Z"}   # these letters move; a photo only shows the final handshape
FLOOR = {"bend": 3.0, "spread": 2.0, "thumb_pos": 0.03, "gap": 0.03, "palm_facing": 4.0, "pointing": 4.0}
FLOOR_ARRAY = np.array([FLOOR[f["kind"]] for f in hf.FEATURES])
SCORE_METHODS = {
    "ranges": "v1: how far the worst feature is outside its 2.5-97.5% range, in tolerance units",
    "max_z": "the largest |z| over all features",
    "mahalanobis": "all z's together, allowing for features that normally move together (e.g. middle and top joint)",
}
MIN_MESSAGE_Z = 1.5    # a feature must be at least this unusual to be mentioned


def wrap_deg(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def circular_mean_deg(a):
    r = np.radians(a)
    return np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean()))


def deviations(F, letter_idx, model):
    """value - letter median for every feature (circular feature: wrapped to -180..180)."""
    D = np.asarray(F, dtype=np.float64) - model["center"][letter_idx]
    D[:, hf.CIRCULAR_MASK] = wrap_deg(D[:, hf.CIRCULAR_MASK])
    return D


def zscores(F, letter_idx, model):
    return deviations(F, letter_idx, model) / model["scale"][letter_idx]


def _fit_letter(Fl):
    c = np.median(Fl, axis=0)
    for j in np.where(hf.CIRCULAR_MASK)[0]:
        c[j] = circular_mean_deg(Fl[:, j])
    D = Fl - c
    D[:, hf.CIRCULAR_MASK] = wrap_deg(D[:, hf.CIRCULAR_MASK])
    mad = np.median(np.abs(D - np.median(D, axis=0)), axis=0)
    s = np.maximum(1.4826 * mad, FLOOR_ARRAY)
    return c, s, D


def learn_model(F, labels, letters, clean_frac=0.02, pct=(2.5, 97.5)):
    """Per letter: median, typical spread, usual range (percentiles, for messages) and the
    correlation structure of the z's (for the Mahalanobis score).
    clean_frac: share of the most unusual training hands of each letter dropped before the final fit
    (mostly MediaPipe glitches, which otherwise make every range too wide)."""
    from sklearn.covariance import LedoitWolf
    labels = np.asarray(labels)
    L, nf = len(letters), F.shape[1]
    model = {"letters": list(letters), "center": np.zeros((L, nf)), "scale": np.ones((L, nf)),
             "lo": np.full((L, nf), -np.inf), "hi": np.full((L, nf), np.inf),
             "prec": np.tile(np.eye(nf), (L, 1, 1)), "n": np.zeros(L, int), "dropped": np.zeros(L, int),
             "pct": pct, "clean_frac": clean_frac, "thresholds": {}}
    for li, letter in enumerate(letters):
        Fl = F[labels == letter]
        if len(Fl) < 5:
            continue
        c, s, D = _fit_letter(Fl)
        if clean_frac and len(Fl) >= 50:
            score = np.sum(np.clip(D / s, -10, 10) ** 2, axis=1)
            keep = score <= np.quantile(score, 1 - clean_frac)
            model["dropped"][li] = int((~keep).sum())
            Fl = Fl[keep]
            c, s, D = _fit_letter(Fl)
        model["center"][li], model["scale"][li], model["n"][li] = c, s, len(Fl)
        model["lo"][li], model["hi"][li] = np.percentile(D, pct[0], axis=0), np.percentile(D, pct[1], axis=0)
        Z = np.clip(D / s, -6, 6)
        model["prec"][li] = np.linalg.inv(LedoitWolf().fit(Z).covariance_)
    return model


def contributions(F, letter_idx, model, method):
    """Per hand and feature: how much that feature adds to the mistake score (bigger = more to blame)."""
    Z = zscores(F, letter_idx, model)
    if method == "max_z":
        return Z ** 2
    if method == "mahalanobis":
        Zc = np.clip(Z, -10, 10)
        return Zc * np.einsum("nij,nj->ni", model["prec"][letter_idx], Zc)
    if method == "ranges":
        D = deviations(F, letter_idx, model)
        out = np.clip(D - model["hi"][letter_idx], 0, None) + np.clip(model["lo"][letter_idx] - D, 0, None)
        return (out / hf.TOL_ARRAY) ** 2
    raise ValueError(method)


def mistake_score(F, letter_idx, model, method):
    C = contributions(F, letter_idx, model, method)
    if method == "mahalanobis":
        return np.sqrt(np.clip(C.sum(1), 0, None))
    return np.sqrt(C.max(1))


def calibrate(F_val, letter_idx_val, model, method, target_false_flag=0.05, min_hands=30):
    """Per-letter threshold = the (1 - target) quantile of the score on correct validation hands of
    that letter. Letters with few validation hands get the overall quantile."""
    s = mistake_score(F_val, letter_idx_val, model, method)
    overall = np.quantile(s, 1 - target_false_flag)
    thr = np.full(len(model["letters"]), overall)
    for li in range(len(model["letters"])):
        m = letter_idx_val == li
        if m.sum() >= min_hands:
            thr[li] = np.quantile(s[m], 1 - target_false_flag)
    return thr


def is_flagged(F, letter_idx, model, method, thresholds=None):
    thr = model["thresholds"][method] if thresholds is None else thresholds
    return mistake_score(F, letter_idx, model, method) > thr[letter_idx]


def top_feature(F, letter_idx, model, method):
    return contributions(F, letter_idx, model, method).argmax(1)


def _pointing_word(center_deg):
    c = float(wrap_deg(center_deg))
    if 45 <= c <= 135:
        return "up"
    if -135 <= c <= -45:
        return "down"
    return "to the side"


def _fmt(v, unit):
    return f"{v:.0f}°" if unit == "deg" else f"{v:.2f}"


def explain(F_row, letter, model, method, max_messages=2):
    """One hand -> (flagged?, flags, messages). Messages are only given when the hand is flagged."""
    li = model["letters"].index(letter)
    F_row = np.asarray(F_row, dtype=np.float64).reshape(1, -1)
    lia = np.array([li])
    score = float(mistake_score(F_row, lia, model, method)[0])
    thr = float(model["thresholds"][method][li])
    if score <= thr:
        return False, [], []
    z = zscores(F_row, lia, model)[0]
    dev = deviations(F_row, lia, model)[0]
    contrib = contributions(F_row, lia, model, method)[0]
    flags = []
    for rank, j in enumerate(np.argsort(-contrib)):
        if contrib[j] <= 0 or (abs(z[j]) < MIN_MESSAGE_Z and rank > 0):
            break
        f = hf.FEATURES[j]
        too_low = z[j] < 0
        c = model["center"][li, j]
        usual = (c + model["lo"][li, j], c + model["hi"][li, j])
        flags.append(dict(feature=f["name"], part=f["part"], components=f["components"], z=float(z[j]),
                          value=float(F_row[0, j]), usual_low=float(usual[0]), usual_high=float(usual[1]),
                          deviation=float(dev[j]), unit=f["unit"], contribution=float(contrib[j]),
                          direction="too low" if too_low else "too high",
                          message=f["msg_low"] if too_low else f["msg_high"]))
    messages, seen = [], set()
    for fl in flags:
        f = hf.FEATURES[hf.FEATURE_INDEX[fl["feature"]]]
        key = (f.get("finger"), fl["direction"]) if f["kind"] == "bend" else fl["feature"]
        if key in seen:
            continue
        seen.add(key)
        text = fl["message"]
        if fl["feature"] == "pointing":
            text += f", so your fingers point {_pointing_word(model['center'][li, hf.FEATURE_INDEX['pointing']])}"
            detail = f"{abs(fl['deviation']):.0f}° off the usual direction"
        else:
            detail = (f"usual for {letter}: {_fmt(fl['usual_low'], fl['unit'])} to {_fmt(fl['usual_high'], fl['unit'])}, "
                      f"yours: {_fmt(fl['value'], fl['unit'])}")
        messages.append(f"{text} [{fl['part']}; {detail}]")
        if len(messages) >= max_messages:
            break
    return True, flags, messages


def diagnose(points, intended, fb, max_messages=2):
    """The coach's feedback call.
    points: 21 x 3 normalized points (Left hands already mirrored). intended: the letter the learner meant.
    fb: the bundle Notebook 3 saves (results/models/letter_feedback.joblib)."""
    model = fb["model"]
    if intended not in model["letters"]:
        raise ValueError(f"No model for '{intended}'. Known letters: {model['letters']}")
    F = hf.compute_features(points, fb["palm_sign"])
    flagged, flags, messages = explain(F[0], intended, model, fb["method"], max_messages)
    note = (f"{intended} is a moving letter; only the handshape in this photo was checked."
            if intended in MOTION_LETTERS else None)
    return {"intended": intended, "ok": not flagged, "messages": messages, "flags": flags, "note": note}
