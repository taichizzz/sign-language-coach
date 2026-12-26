"""Per-part feedback for moving word signs (written by Notebook 5). Version 4.

Version 4 (after the external review): the coach no longer gives "both hands" advice. Our training
signers (Kaggle) sign almost everything one-handed, so a visible second hand mostly means a two-handed
VERSION of the sign that the coach has never seen, not a mistake. When the other hand is seen in more
than TWO_HAND_SHARE of the frames and the sign's correct examples are one-handed, explain() returns
status "unsupported" with "I can't assess this version of the sign yet" instead of a correction, and
evaluations count such attempts as SKIPPED, apart from flags. The "both hands" score is still computed
(for analysis) but never flags or ranks a part. The sign models and thresholds are unchanged.

Diagnosis is a separate task from recognition: the learner says which sign they MEANT, and the
attempt is compared only with correct videos of that sign. The GRU is not used.

How one attempt is checked:
1. describe   every frame -> 23 hand features (hand_features.py from Notebook 3: finger bends,
              spreads, thumb, palm facing, pointing) + where the hand is in body coordinates.
2. DTW        dynamic time warping lines the attempt up with the sign's TEMPLATE (a typical correct
              video), so each moment of the attempt is compared with the same MOMENT of the sign,
              even if the learner was slower, faster, or paused.
3. summary    after DTW, one number per feature for the whole attempt:
                hand features     the average difference from the sign's usual value, over all moments
                location          the average offset from the sign's usual path (WHERE)
                movement          movement size, net movement sideways / up-down, and how far the path's
                                  SHAPE is from the usual one once the offset is removed (HOW)
                both hands        share of frames where the other hand is seen
4. z-scores   each summary number is compared with the same number for CORRECT videos of that sign
              by OTHER signers (cross-fitting: the model that scores a training signer never saw that
              signer). z = (value - median) / typical spread (1.4826 x MAD). Because the spreads come
              from unseen signers, a new learner who signs a bit differently is not punished for it.
5. parts      part score = the largest |z| among its features. A part is wrong when its score is above
              that sign's threshold for the part, set so ~5% of correct videos (unseen signers) get any flag.
6. messages   the worst feature of each wrong part -> one sentence, with when in the sign it is worst.
"""
import numpy as np
import hand_features as hf

PARTS = ["handshape", "palm orientation", "location", "movement", "both hands"]
COACHED_PARTS = ["handshape", "palm orientation", "location", "movement"]   # parts that can be flagged / ranked
COACHED = np.array([p in COACHED_PARTS for p in PARTS])
TWO_HAND_SHARE = 0.3          # other hand seen in more than 30% of frames = a two-handed attempt
UNSUPPORTED_MESSAGE = ("I can't assess this version of the sign yet: it uses both hands, and the coach has only "
                       "learned one-handed examples of it.")
CENTER_POINTS = [0, 5, 9, 13, 17]

# ---- frame features: the 23 hand features of Notebook 3 ----
FRAME_FEATURES = hf.FEATURES
FRAME_CIRC = hf.CIRCULAR_MASK
FLOOR = {"bend": 3.0, "spread": 2.0, "thumb_pos": 0.03, "gap": 0.03, "palm_facing": 4.0, "pointing": 4.0}
FRAME_FLOOR = np.array([FLOOR[f["kind"]] for f in FRAME_FEATURES])
ALIGN_MASK = ~FRAME_CIRC          # DTW uses every hand feature except the circular 'pointing' angle

# ---- per-attempt features computed without the template ----
RAW_NAMES = ["move_size", "move_side", "move_height", "other_hand", "repeats"]

# ---- the summary features that are scored (23 hand features + 7 below) ----
SEQ_FEATURES = [
    dict(name="loc_side", part="location", unit="sw", floor=0.04, one_sided=False,
         msg_low="Move your hand more toward your signing-hand side",
         msg_high="Move your hand more toward the middle of your body"),
    dict(name="loc_height", part="location", unit="sw", floor=0.04, one_sided=False,
         msg_low="Hold your hand higher", msg_high="Hold your hand lower"),
    dict(name="move_size", part="movement", unit="sw", floor=0.015, one_sided=False,
         msg_low="Make the movement bigger", msg_high="Make the movement smaller"),
    dict(name="move_side", part="movement", unit="sw", floor=0.03, one_sided=False,
         msg_low="Move more toward your signing-hand side during the sign",
         msg_high="Move more toward the middle of your body during the sign"),
    dict(name="move_height", part="movement", unit="sw", floor=0.03, one_sided=False,
         msg_low="Move more upward during the sign", msg_high="Move more downward during the sign"),
    dict(name="move_match", part="movement", unit="x", floor=0.1, one_sided=False,
         msg_low="Move your hand the way the sign goes: same direction and about the same distance",
         msg_high="Make the movement smaller"),
    dict(name="path_error", part="movement", unit="sw", floor=0.015, one_sided=True,
         msg_low="", msg_high="Follow the path of the sign more closely"),
    dict(name="repeats", part="movement", unit="count", floor=0.5, one_sided=False,
         msg_low="Repeat the movement more times", msg_high="Do the movement fewer times, without extra shaking"),
    dict(name="other_hand", part="both hands", unit="share", floor=0.1, one_sided=False,
         msg_low="Use your other hand too", msg_high="This sign uses only one hand; keep your other hand down"),
    dict(name="closure_knuckles", part="handshape", unit="deg", floor=6.0, one_sided=False,
         msg_low="Close your hand more: bend all four fingers more at the knuckles",
         msg_high="Bend your fingers less at the knuckles"),
    dict(name="closure_middle", part="handshape", unit="deg", floor=6.0, one_sided=False,
         msg_low="Close your hand more: bend all four fingers more at the middle joints",
         msg_high="Bend your fingers less at the middle joints"),
    dict(name="closure_tips", part="handshape", unit="deg", floor=6.0, one_sided=False,
         msg_low="Curl your fingertips more", msg_high="Curl your fingertips less"),
]
SEQ_NAMES = [f["name"] for f in SEQ_FEATURES]
SUMMARY = ([dict(name=f["name"], part=f["part"], unit=f["unit"], floor=FLOOR[f["kind"]], one_sided=False, frame=j,
                 msg_low=f["msg_low"], msg_high=f["msg_high"], circular=bool(f["circular"]))
            for j, f in enumerate(FRAME_FEATURES)] +
           [dict(f, frame=None, circular=False) for f in SEQ_FEATURES])
SUM_NAMES = [f["name"] for f in SUMMARY]
SUM_PART = np.array([f["part"] for f in SUMMARY])
SUM_FLOOR = np.array([f["floor"] for f in SUMMARY])
SUM_ONE_SIDED = np.array([f["one_sided"] for f in SUMMARY])
SUM_CIRC = np.array([f["circular"] for f in SUMMARY])
N_FRAME = len(FRAME_FEATURES)
# The 12 joints of the four fingers. How tightly the WHOLE hand is closed differs a lot between people and with
# the camera angle (a fist seen from the front looks looser to MediaPipe). So it is scored once, as
# 'closure' (average bend of the knuckles, of the middle joints and of the fingertip joints, compared with the
# usual), and each joint is scored after removing its level's average ("this finger differs from your others").
FINGER_JOINTS = np.array([f["name"].split("_")[0] in ("index", "middle", "ring", "pinky") and f["name"].endswith("_bend")
                          for f in FRAME_FEATURES])
JOINT_LEVELS = [np.where(FINGER_JOINTS & np.array([f["name"].endswith(f"_{lv}_bend") for f in FRAME_FEATURES]))[0]
                for lv in ("mcp", "pip", "dip")]


def wrap_deg(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


# ------------------------------------------------------------------ 1. describe
def hand_center(body_dom):
    """(..., T, 21, 2) body coordinates -> (..., T, 2) as (side, height): side > 0 = toward the
    signing-hand side, height > 0 = up (shoulder line = 0, 1 unit = shoulder width)."""
    c = body_dom[..., CENTER_POINTS, :].mean(-2)
    return np.stack([c[..., 0], -c[..., 1]], axis=-1)


def count_reversals(c, min_swing=0.05, rel_swing=0.25):
    """How many times the hand changes direction along its main line of movement
    (one back-and-forth = 1 change). Small wobbles below the swing threshold are ignored."""
    x = c - c.mean(0)
    if np.allclose(x, 0):
        return 0.0
    axis = np.linalg.svd(x, full_matrices=False)[2][0]
    p = x @ axis
    p = np.convolve(np.pad(p, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    h = max(min_swing, rel_swing * (p.max() - p.min()))
    trend, ext, changes = 0, p[0], 0
    for v in p[1:]:
        if trend == 0:
            if v - ext > h:
                trend, ext = 1, v
            elif ext - v > h:
                trend, ext = -1, v
        elif trend == 1:
            if v > ext:
                ext = v
            elif ext - v > h:
                trend, ext, changes = -1, v, changes + 1
        else:
            if v < ext:
                ext = v
            elif v - ext > h:
                trend, ext, changes = 1, v, changes + 1
    return float(changes)


def describe(shape_dom, body_dom, present_other, palm_sign=1.0):
    """One attempt (T frames) -> F (T, 23) hand features, C (T, 2) hand position,
    raw (5,) [move_size, move_side, move_height, other_hand, repeats]."""
    F = hf.compute_features(shape_dom, palm_sign)
    C = hand_center(body_dom)
    k = max(1, len(C) // 10)
    net = C[-k:].mean(0) - C[:k].mean(0)
    size = np.sqrt(np.mean(np.sum((C - C.mean(0)) ** 2, axis=1)))
    raw = np.array([size, net[0], net[1], float(np.mean(present_other)), count_reversals(C)])
    return F, C, raw


def describe_many(shape_dom, body_dom, present_other, palm_sign=1.0):
    out = [describe(s, b, p, palm_sign) for s, b, p in zip(shape_dom, body_dom, present_other)]
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out]), np.stack([o[2] for o in out])


# ------------------------------------------------------------------ 2. DTW
def dtw_path(A, B, band_frac=0.3):
    """Dynamic time warping between A (n, d) and B (m, d) with a Sakoe-Chiba band.
    Returns (average cost along the best path, list of (i, j) pairs)."""
    n, m = len(A), len(B)
    C = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    band = max(int(np.ceil(band_frac * max(n, m))), abs(n - m) + 1)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        c = int(round(i * m / n))
        for j in range(max(1, c - band), min(m, c + band) + 1):
            D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        step = np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]])
        i, j = (i - 1, j - 1) if step == 0 else ((i - 1, j) if step == 1 else (i, j - 1))
    return D[n, m] / (n + m), path[::-1]


def warp(X, path, m, circular=None):
    """Put the attempt on the template's time axis: template moment j gets the mean of the
    attempt frames DTW matched to it (circular features: the circular mean)."""
    out = np.zeros((m, X.shape[1]))
    cnt = np.zeros(m)
    circ = np.zeros(X.shape[1], bool) if circular is None else circular
    S = np.zeros((m, X.shape[1])); Cc = np.zeros((m, X.shape[1]))
    for i, j in path:
        out[j] += X[i]; cnt[j] += 1
        if circ.any():
            r = np.radians(X[i, circ]); S[j, circ] += np.sin(r); Cc[j, circ] += np.cos(r)
    out /= np.maximum(cnt, 1)[:, None]
    if circ.any():
        out[:, circ] = np.degrees(np.arctan2(S[:, circ], Cc[:, circ]))
    return out


def align_rep(F, C, M):
    """What DTW compares: hand features and hand position, each divided by its typical spread."""
    return np.concatenate([F[:, ALIGN_MASK] / M["align_scale"], C / M["loc_scale"] * M["loc_weight"]], axis=1)


# ------------------------------------------------------------------ 3. templates and summaries
def _circ_median(X, circ, axis=0):
    c = np.median(X, axis=axis)
    if circ is not None and circ.any():
        r = np.radians(X[..., circ])
        c[..., circ] = np.degrees(np.arctan2(np.sin(r).mean(axis), np.cos(r).mean(axis)))
    return c


def _fit_templates(F, C, labels, signs, M, n_template, rng):
    """Per sign: template (for DTW), usual hand features and usual path at every moment."""
    out = {}
    for s in signs:
        idx = np.where(labels == s)[0]
        if len(idx) < 5:
            continue
        reps = [align_rep(F[i], C[i], M) for i in idx]
        sub = rng.choice(len(idx), min(n_template, len(idx)), replace=False)
        dist = np.zeros((len(sub), len(sub)))
        for a in range(len(sub)):
            for b in range(a + 1, len(sub)):
                dist[a, b] = dist[b, a] = dtw_path(reps[sub[a]], reps[sub[b]], M["band_frac"])[0]
        template = reps[sub[dist.sum(1).argmin()]]          # the most typical video (medoid) ...
        T = len(template)
        for _ in range(2):                                  # ... refined: median of all videos aligned to it
            paths = [dtw_path(r, template, M["band_frac"])[1] for r in reps]
            template = np.median(np.stack([warp(r, p, T) for r, p in zip(reps, paths)]), axis=0)
        WF = np.stack([warp(F[i], p, T, FRAME_CIRC) for i, p in zip(idx, paths)])
        WC = np.stack([warp(C[i], p, T) for i, p in zip(idx, paths)])
        cF = _circ_median(WF, FRAME_CIRC)
        dF = WF - cF
        dF[..., FRAME_CIRC] = wrap_deg(dF[..., FRAME_CIRC])
        sF = np.maximum(1.4826 * np.median(np.abs(dF), axis=0), FRAME_FLOOR)
        out[s] = dict(template=template, center_F=cF, scale_F=sF, center_C=np.median(WC, axis=0), n_fit=len(idx))
    return out


def _summary(F, C, raw, tpl, M):
    """One attempt + one sign's template -> (summary vector, details used for messages)."""
    rep = align_rep(F, C, M)
    cost, path = dtw_path(rep, tpl["template"], M["band_frac"])
    T = len(tpl["template"])
    WF, WC = warp(F, path, T, FRAME_CIRC), warp(C, path, T)
    dF = WF - tpl["center_F"]
    dF[:, FRAME_CIRC] = wrap_deg(dF[:, FRAME_CIRC])
    dC = WC - tpl["center_C"]
    off = dC.mean(0)
    path_err = np.sqrt(np.mean(np.sum((dC - off) ** 2, axis=1)))
    # how much of the usual movement the attempt makes, moment by moment (1 = same, 0 = none, < 0 = backwards)
    vt, va = np.diff(tpl["center_C"], axis=0), np.diff(WC, axis=0)
    match = float(np.sum(va * vt) / max(np.sum(vt * vt), 1e-6))
    hand = dF.mean(0)
    closure = [float(hand[jj].mean()) for jj in JOINT_LEVELS]
    for jj, c in zip(JOINT_LEVELS, closure):
        hand[jj] -= c
    x = np.concatenate([hand, [off[0], off[1], raw[0], raw[1], raw[2], match, path_err, raw[4], raw[3]], closure])
    return x, dict(dF=dF, dC=dC, WF=WF, WC=WC, path=path, dtw_cost=cost)


def _sign_stats(Xs, gs, signer_spread=True):
    """Median, typical spread, usual range and part covariances of one sign's out-of-signer summaries."""
    from sklearn.covariance import LedoitWolf
    c = _circ_median(Xs, SUM_CIRC)
    D = Xs - c
    D[:, SUM_CIRC] = wrap_deg(D[:, SUM_CIRC])
    sc = 1.4826 * np.median(np.abs(D), axis=0)
    if signer_spread:
        # People differ: one person's habits (a looser fist, a hand held a bit higher) shift ALL their videos.
        # Spread = within-person spread (+) spread of the signers' own medians (both robust).
        meds = {g: np.median(D[gs == g], axis=0) for g in np.unique(gs) if (gs == g).sum() >= 3}
        if len(meds) >= 4:
            Mg = np.stack(list(meds.values()))
            within = np.concatenate([D[gs == g] - meds[g] for g in meds])
            sw = 1.4826 * np.median(np.abs(within), axis=0)
            sb = 1.4826 * np.median(np.abs(Mg - np.median(Mg, axis=0)), axis=0)
            sc = np.maximum(sc, np.sqrt(sw ** 2 + sb ** 2))
    sc = np.maximum(sc, SUM_FLOOR)
    lo, hi = np.percentile(D, 5, axis=0), np.percentile(D, 95, axis=0)
    Z = np.clip(D / sc, -10, 10)
    prec = {}
    for p in PARTS:
        cols = SUM_PART == p
        if cols.sum() > 1:
            prec[p] = np.linalg.inv(LedoitWolf().fit(Z[:, cols]).covariance_)
    return dict(sum_center=c, sum_scale=sc, sum_lo=c + lo, sum_hi=c + hi, n=len(Xs), prec=prec)


def _zs_stats(x, m):
    d = x - m["sum_center"]
    d[SUM_CIRC] = wrap_deg(d[SUM_CIRC])
    return np.clip(d / m["sum_scale"], -20, 20)


def learn_word_models(F, C, R, labels, signs, groups=None, palm_sign=1.0, n_template=40, band_frac=0.3,
                      loc_weight=2.0, n_folds=5, seed=0, progress=None, signer_spread=True):
    """F (N, T, 23), C (N, T, 2), R (N, 4) from describe_many on CORRECT training videos; groups = signer ids.
    1. Cross-fitting: signers are split into n_folds groups; each group's videos are summarized with templates
       learned WITHOUT that group, so their summaries look like those of an unseen learner.
    2. Per sign: median and typical spread of every summary number over these out-of-signer summaries.
    3. Final templates from all training videos."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    groups = np.arange(len(labels)) if groups is None else np.asarray(groups)
    flatF = F.reshape(-1, F.shape[-1])[:, ALIGN_MASK]
    M = {"version": 3, "signs": list(signs), "palm_sign": palm_sign, "band_frac": band_frac, "loc_weight": loc_weight,
         "align_scale": np.maximum(1.4826 * np.median(np.abs(flatF - np.median(flatF, 0)), 0), FRAME_FLOOR[ALIGN_MASK]),
         "loc_scale": max(float(1.4826 * np.median(np.abs(C.reshape(-1, 2) - np.median(C.reshape(-1, 2), 0)))), 0.05),
         "per_sign": {}, "thresholds": {}, "target_false_flag": None, "part_method": "mahalanobis",
         "signer_spread": bool(signer_spread)}
    people = np.unique(groups)
    rng.shuffle(people)
    fold_of = {p: k % n_folds for k, p in enumerate(people)}
    fold = np.array([fold_of[g] for g in groups])
    X_oof = np.full((len(labels), len(SUMMARY)), np.nan)
    it = progress(range(n_folds), desc="cross-fitting") if progress else range(n_folds)
    for k in it:
        tr, ho = fold != k, np.where(fold == k)[0]
        tpls = _fit_templates(F[tr], C[tr], labels[tr], signs, M, n_template, rng)
        for i in ho:
            if labels[i] in tpls:
                X_oof[i] = _summary(F[i], C[i], R[i], tpls[labels[i]], M)[0]
    tpls = _fit_templates(F, C, labels, signs, M, n_template, rng)
    for s, t in tpls.items():
        ok = (labels == s) & np.isfinite(X_oof[:, 0])
        Xs, gs = X_oof[ok], groups[ok]
        M["per_sign"][s] = dict(t, **_sign_stats(Xs, gs, signer_spread))
    M["oof_X"], M["oof_signs"], M["oof_groups"] = X_oof, labels, groups
    return M


# ------------------------------------------------------------------ 4. scoring
def _zs(x, sign, M):
    return _zs_stats(x, M["per_sign"][sign])


PART_METHOD_HELP = "max: the largest |z| of the part; mahalanobis (default): all its z values together, allowing for features that move together"


def _part_scores(z, sign=None, M=None):
    a = np.where(SUM_ONE_SIDED, np.clip(z, 0, None), np.abs(z))
    out = np.array([a[SUM_PART == p].max() for p in PARTS])
    if M is not None and M.get("part_method") == "mahalanobis":
        for k, p in enumerate(PARTS):
            P = M["per_sign"][sign]["prec"].get(p)
            if P is not None:
                zz = np.clip(z[SUM_PART == p], -10, 10)
                out[k] = np.sqrt(max(zz @ P @ zz, 0) / len(zz)) * np.sqrt(2)
    return out, a


def analyze(F, C, raw, sign, M):
    """One attempt -> part scores and everything explain() needs."""
    x, det = _summary(F, C, raw, M["per_sign"][sign], M)
    z = _zs(x, sign, M)
    scores, a = _part_scores(z, sign, M)
    return dict(scores=scores, z=z, a=a, x=x, **det)


def part_scores_many(F, C, R, signs_of, M):
    return np.stack([analyze(F[i], C[i], R[i], s, M)["scores"] for i, s in enumerate(signs_of)])


def oof_part_scores(M):
    """Part scores of the training videos, each scored as an unseen signer (from the cross-fitting)."""
    ok = np.isfinite(M["oof_X"][:, 0])
    S = np.stack([_part_scores(_zs(x, s, M), s, M)[0] for x, s in zip(M["oof_X"][ok], M["oof_signs"][ok])])
    return S, M["oof_signs"][ok]


MIN_THRESHOLD = 2.0   # a part is never flagged for less than 2 typical spreads


def calibrate(scores_val, signs_val, M, target_false_flag=0.05, min_videos=30, use_training=True,
              max_sign_false_flag=0.10):
    """Per sign and part: threshold = the q-quantile of that part's score on correct videos of unseen
    signers (validation signers + training signers scored by cross-fitting, so ~17 signers instead of 3).
    q is the smallest value for which at most target_false_flag of these videos get any flag."""
    S, sg = np.asarray(scores_val), np.asarray(signs_val)
    if use_training:
        So, so = oof_part_scores(M)
        S, sg = np.concatenate([S, So]), np.concatenate([sg, so])
    best = None
    for q in np.linspace(0.90, 1.0, 201):
        pooled = np.quantile(S, q, axis=0, method="higher")
        thr = {s: np.maximum(np.quantile(S[sg == s], q, axis=0, method="higher") if (sg == s).sum() >= min_videos
                             else pooled, MIN_THRESHOLD) for s in M["signs"]}
        ff = np.mean([np.any(S[i] > thr[s]) for i, s in enumerate(sg)])
        best = (q, thr, ff)
        if ff <= target_false_flag + 1e-9:
            break
    # No single sign may nag much more than the rest: if a sign still flags more than max_sign_false_flag of
    # its correct videos, all its thresholds are raised together until it does not.
    q, thr, _ = best
    if max_sign_false_flag is not None:
        for s in M["signs"]:
            m = sg == s
            if m.sum() < min_videos:
                continue
            f = 1.0
            while np.mean(np.any(S[m] > thr[s] * f, axis=1)) > max_sign_false_flag + 1e-9 and f < 3:
                f *= 1.02
            thr[s] = thr[s] * f
        ff = np.mean([np.any(S[i] > thr[s]) for i, s in enumerate(sg)])
        best = (q, thr, ff)
    M["thresholds"], M["q"], M["target_false_flag"] = best[1], float(best[0]), target_false_flag
    return best[2]


def coach_ratios(scores, signs_of, M, scale=1.0):
    """(N, 5) score / threshold / scale, with the parts the coach does not judge ("both hands") set to 0.
    A part is flagged when its ratio is above 1. scale > 1 makes the coach stricter about flagging
    (used to match a false-flag target on validation without changing the saved thresholds)."""
    scores = np.atleast_2d(np.asarray(scores, dtype=float))
    thr = np.stack([M["thresholds"][s] for s in np.atleast_1d(signs_of)])
    return np.where(COACHED, scores / thr / scale, 0.0)


def flagged_parts(scores, signs_of, M, scale=1.0):
    """(N, 5) bool: which parts are flagged for each attempt ("both hands" never is)."""
    return coach_ratios(scores, signs_of, M, scale) > 1


def blamed_part(scores, signs_of, M, scale=1.0):
    """Index of the part with the largest score / threshold (the one the coach would mention first)."""
    return np.argmax(coach_ratios(scores, signs_of, M, scale), axis=1)


def other_hand_share(raw):
    """Share of frames where the other hand is seen (from describe()'s raw vector)."""
    return float(np.asarray(raw)[..., RAW_NAMES.index("other_hand")])


def assessable(raw, sign, M):
    """False when the attempt uses both hands but the sign's correct examples are one-handed:
    the coach has no reference for that version and must not correct it."""
    usual = float(M["per_sign"][sign]["sum_center"][SUM_NAMES.index("other_hand")])
    return not (other_hand_share(raw) > TWO_HAND_SHARE and usual <= TWO_HAND_SHARE)


def assessable_many(R, signs_of, M):
    return np.array([assessable(r, s, M) for r, s in zip(R, signs_of)], dtype=bool)


# ------------------------------------------------------------------ 5. messages
REF_WORDS = [("forehead", 2), ("eyes and nose", 0), ("chin", 1)]


def where_is(pos, refs):
    """(side, height) -> 'near your chin' etc. refs: (7, 2) body-coordinate reference points
    (nose, chin, forehead, shoulders, elbows; y down) for the person, or None for an average body."""
    if refs is None:
        refs = np.array([[0, -1.2], [0, -0.75], [0, -1.6], [0.5, 0], [-0.5, 0], [0.7, 1.0], [-0.7, 1.0]])
    pts = {name: (refs[i, 0], -refs[i, 1]) for name, i in REF_WORDS}
    pts.update({"chest": (0.0, -0.5), "shoulder": (0.6, 0.0), "stomach": (0.0, -1.3),
                "side, below the shoulder": (0.9, -0.6), "side of your head": (0.6, -1.2)})
    name = min(pts, key=lambda n: (pos[0] - pts[n][0]) ** 2 + (pos[1] - pts[n][1]) ** 2)
    return f"near your {name}" if not name.startswith("side,") else f"at your {name}"


def _when(dev, scale):
    """Moment where a hand feature is furthest off (in typical spreads), as words."""
    z = dev / scale
    if np.mean(np.abs(z) > 2) > 0.6:
        return "throughout the sign"
    r = int(np.argmax(np.abs(z))) / max(len(z) - 1, 1)
    return "at the start" if r < 1 / 3 else ("in the middle" if r < 2 / 3 else "at the end")


def _fmt(v, unit):
    return f"{v:.0f}°" if unit == "deg" else (f"{v:.0f}" if unit == "count" else f"{v:.2f}")


def explain(F, C, raw, sign, M, refs=None, max_messages=2, min_z=1.5):
    """One attempt -> {'status', 'ok', 'parts' (flagged), 'messages', 'first_part', 'scores'}.
    status: "ok" (nothing to correct), "flagged" (messages), or "unsupported" (two-handed version of a sign the
    coach only knows one-handed: ok is None and the only message is UNSUPPORTED_MESSAGE).
    first_part: the part of the first message actually shown ("-" if none).
    refs: the learner's (7, 2) reference points (optional; makes 'near your chin' more accurate)."""
    a = analyze(F, C, raw, sign, M)
    m = M["per_sign"][sign]
    thr = M["thresholds"][sign]
    if not assessable(raw, sign, M):
        return {"intended": sign, "status": "unsupported", "ok": None, "parts": [], "messages": [UNSUPPORTED_MESSAGE],
                "first_part": "-", "scores": dict(zip(PARTS, np.round(a["scores"], 2))),
                "thresholds": dict(zip(PARTS, np.round(thr, 2)))}
    ratio = coach_ratios(a["scores"], [sign], M)[0]
    flagged = [p for p in np.argsort(-ratio) if ratio[p] > 1]
    shown = []
    messages = []
    for p in flagged:
        part = PARTS[p]
        cand = np.where(SUM_PART == part)[0]
        j = int(cand[np.argmax(a["a"][cand])])
        if a["a"][j] < min_z:
            continue
        f, z = SUMMARY[j], a["z"][j]
        text = f["msg_low"] if z < 0 else f["msg_high"]
        if f["frame"] is not None:
            k = f["frame"]
            yours = float(np.mean(a["WF"][:, k])) if not f["circular"] else None
            usual_mid = m["center_F"][:, k].mean()
            if f["circular"]:
                detail = f"{abs(a['x'][j] - m['sum_center'][j]):.0f}° off the usual direction"
            elif FINGER_JOINTS[k]:
                detail = (f"compared with your other fingers: {a['x'][j]:+.0f}°, usual for {sign}: "
                          f"{m['sum_lo'][j]:+.0f}° to {m['sum_hi'][j]:+.0f}°")
            else:
                lo = usual_mid + (m["sum_lo"][j] - 0)
                hi = usual_mid + (m["sum_hi"][j] - 0)
                detail = (f"usual for {sign}: {_fmt(lo, f['unit'])} to {_fmt(hi, f['unit'])}, "
                          f"yours: {_fmt(yours, f['unit'])}")
            messages.append(f"{text}, {_when(a['dF'][:, k], m['scale_F'][:, k])} [{part}; {detail}]")
            shown.append(part)
            if len(messages) >= max_messages:
                break
            continue
        if f["name"] in ("loc_side", "loc_height"):
            usual_pos, yours_pos = m["center_C"].mean(0), a["WC"].mean(0)
            u, y = where_is(usual_pos, refs), where_is(yours_pos, refs)
            if u != y:
                detail = f"usual: {u}, yours: {y}"
            else:
                kk = 1 if f["name"] == "loc_height" else 0
                words = ("higher", "lower") if kk == 1 else ("further to your signing side", "further toward the middle")
                diff = yours_pos[kk] - usual_pos[kk]
                detail = f"usual: {u}; yours is {abs(diff):.2f} shoulder widths {words[0] if diff > 0 else words[1]}"
        elif f["name"] == "path_error":
            d = a["dC"] - a["dC"].mean(0)
            k = int(np.argmax(np.linalg.norm(d, axis=1)))
            if abs(d[k, 1]) >= abs(d[k, 0]):
                fix = "lower" if d[k, 1] > 0 else "higher"
            else:
                fix = "more toward the middle" if d[k, 0] > 0 else "more toward your signing-hand side"
            rr = k / max(len(d) - 1, 1)
            when = "at the start" if rr < 1 / 3 else ("in the middle" if rr < 2 / 3 else "at the end")
            text = f"{text}: {when} of the sign your hand should be {fix}"
            detail = f"path off by {a['x'][j]:.2f} shoulder widths, usual: {m['sum_center'][j]:.2f}"
        elif f["name"].startswith("closure_"):
            dev = a["x"][j]
            detail = (f"your fingers are bent {abs(dev):.0f}° {'less' if dev < 0 else 'more'} than usual; "
                      f"signers usually differ by {m['sum_lo'][j]:+.0f}° to {m['sum_hi'][j]:+.0f}°")
        else:
            detail = (f"usual for {sign}: {_fmt(m['sum_lo'][j], f['unit'])} to {_fmt(m['sum_hi'][j], f['unit'])}, "
                      f"yours: {_fmt(a['x'][j], f['unit'])}")
        messages.append(f"{text} [{part}; {detail}]")
        shown.append(part)
        if len(messages) >= max_messages:
            break
    return {"intended": sign, "status": "ok" if not flagged else "flagged", "ok": len(flagged) == 0,
            "parts": [PARTS[p] for p in flagged], "messages": messages, "first_part": shown[0] if shown else "-",
            "scores": dict(zip(PARTS, np.round(a["scores"], 2))),
            "thresholds": dict(zip(PARTS, np.round(thr, 2)))}


# ------------------------------------------------------------------ 6. synthetic mistakes
MISTAKE_KINDS = ["handshape", "palm orientation", "location", "movement"]
DEFAULT_SIZE = {"bend": 40.0, "palm_turn": 60.0, "shift": 0.4, "shrink": 0.2, "shake": 0.15}


def _rotate(p, which, center, axis, deg):
    a = axis / max(np.linalg.norm(axis), 1e-9)
    t = np.radians(deg)
    v = p[which] - center
    v = v * np.cos(t) + np.cross(a, v) * np.sin(t) + np.outer(v @ a, a) * (1 - np.cos(t))
    p = p.copy(); p[which] = v + center
    return p


def _bend(p, finger, deg, palm_sign):
    m, pip, dip, tip = hf.FINGER_POINTS[finger]
    _, across, n = (v[0] for v in hf.palm_frame(p, palm_sign))
    for joint, distal in [(pip, [dip, tip]), (m, [pip, dip, tip])]:
        axis = np.cross(p[distal[0]] - p[joint], n)
        if np.linalg.norm(axis) < 1e-6:
            axis = -across
        p = _rotate(p, distal, p[joint], axis, deg)
    return p


def _body_from_shape(shape, body):
    """Keep the body-coordinate copy of the hand in step with a changed hand shape."""
    s = np.linalg.norm(body[:, 9] - body[:, 0], axis=1) / np.maximum(np.linalg.norm(shape[:, 9, :2], axis=1), 1e-6)
    return body[:, :1] + shape[..., :2] * s[:, None, None]


def make_word_mistake(shape, body, sign, kind, M, rng, size=None):
    """One correct attempt (shape (T,21,3), body (T,21,2) of the signing hand) -> the same attempt with
    exactly ONE part changed, always away from the sign's usual value. Returns (shape, body, detail)."""
    size = size or DEFAULT_SIZE
    m = M["per_sign"][sign]
    ps = M["palm_sign"]
    shape, body = shape.copy(), body.copy()
    if kind == "handshape":
        finger = ["index", "middle", "ring", "pinky"][rng.integers(4)]
        im, ip = hf.FEATURE_INDEX[f"{finger}_mcp_bend"], hf.FEATURE_INDEX[f"{finger}_pip_bend"]
        bent = (m["center_F"][:, im].mean() + m["center_F"][:, ip].mean()) / 2 > 45
        new = []
        for p in shape:
            d = size["bend"]
            if bent:
                now = hf.compute_features(p, ps)[0]
                d = -min(d, max(now[im], now[ip]))
            new.append(_bend(p, finger, d, ps))
        shape = np.stack(new)
        return shape, _body_from_shape(shape, body), f"{'straightened' if bent else 'bent'} {finger}"
    if kind == "palm orientation":
        j = hf.FEATURE_INDEX["palm_facing"]
        best = None
        for sgn in (1, -1):
            cand = np.stack([_rotate(p, list(range(21)), p[0], p[9] - p[0], sgn * size["palm_turn"]) for p in shape])
            dev = np.abs(hf.compute_features(cand, ps)[:, j] - m["center_F"][:, j].mean()).mean()
            if best is None or dev > best[0]:
                best = (dev, cand)
        shape = best[1]
        return shape, _body_from_shape(shape, body), "palm turned"
    if kind == "location":
        usual_h = m["center_C"][:, 1].mean()
        sgn = -1.0 if usual_h > -0.4 else 1.0            # high signs move down, low signs move up
        if rng.random() < 0.3:
            sgn = -sgn
        body[..., 1] -= sgn * size["shift"]               # body y points down
        return shape, body, f"moved {'up' if sgn > 0 else 'down'} {size['shift']:.1f} shoulder widths"
    if kind == "movement":
        c = body[:, CENTER_POINTS].mean(1)
        if rng.random() < 0.5:
            target = c.mean(0) + size["shrink"] * (c - c.mean(0))
            what = "movement left out"
        else:
            # an extra side-to-side shake that the sign doesn't have (3 back-and-forths)
            t = np.linspace(0, 1, len(c))
            target = c + np.stack([size["shake"] * np.sin(2 * np.pi * 3 * t), np.zeros_like(t)], axis=1)
            what = "extra shaking added"
        body = body + (target - c)[:, None, :]
        return shape, body, what
    raise ValueError(kind)
