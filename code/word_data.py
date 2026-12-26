"""Word-sign data for the Sign Language Practice Coach (written by Notebook 4).

Input: one sign video from the Google "Isolated Sign Language Recognition" Kaggle data (asl-signs),
already turned into MediaPipe Holistic points by Google: one parquet file per video, one row per
point per frame, 543 points per frame (468 face, 21 left hand, 33 pose, 21 right hand).
x and y are fractions of the image width and height (y DOWN), z is MediaPipe's rough depth.

What this file does, in order:
  load_parquet    parquet -> array (frames, 543, 3), NaN where MediaPipe found nothing
  canonicalize    pick the signing (dominant) hand, fill short gaps, cut empty frames,
                  move everything into BODY coordinates (origin between the shoulders,
                  1 unit = shoulder width, x toward the signing-hand side, y down),
                  and normalize each hand's SHAPE the same way as Notebook 1 (wrist at origin,
                  wrist -> middle knuckle = 1)
  resample        stretch every video to the same number of frames
  gru_features    the 148 numbers per frame the GRU reads
"""
import numpy as np
import pandas as pd

N_LANDMARKS = 543
TYPE_OFFSET = {"face": 0, "left_hand": 468, "pose": 489, "right_hand": 522}
LH0, RH0, POSE0 = 468, 522, 489
POSE_NOSE, POSE_LSH, POSE_RSH, POSE_LEL, POSE_REL = 0, 11, 12, 13, 14
FACE_FOREHEAD, FACE_CHIN = 10, 152
REF_NAMES = ["nose", "chin", "forehead", "shoulder_dom", "shoulder_other", "elbow_dom", "elbow_other"]
CENTER_POINTS = [0, 5, 9, 13, 17]   # wrist + 4 knuckles = "where the hand is"
DOM, OTHER = 0, 1


def load_parquet(path_or_file):
    """One video -> float32 array (frames, 543, 3). Works whatever order the rows are in."""
    df = pd.read_parquet(path_or_file, columns=["frame", "type", "landmark_index", "x", "y", "z"])
    frames, fidx = np.unique(df["frame"].to_numpy(), return_inverse=True)
    lidx = df["type"].map(TYPE_OFFSET).to_numpy() + df["landmark_index"].to_numpy()
    arr = np.full((len(frames), N_LANDMARKS, 3), np.nan, dtype=np.float32)
    arr[fidx, lidx] = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
    return arr


def _fill_short_gaps(h, ok, max_gap):
    """Linear interpolation over gaps of at most max_gap missing frames (MediaPipe often loses
    a hand for a frame or two in fast movement). Returns filled points and the new 'seen' mask."""
    h, ok = h.copy(), ok.copy()
    idx = np.where(ok)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            t = ((np.arange(a + 1, b) - a) / (b - a))[:, None, None]
            h[a + 1:b] = h[a] * (1 - t) + h[b] * t
            ok[a + 1:b] = True
    return h, ok


def _hold_nearest(x, ok):
    """Fill frames that are still missing with the nearest seen frame (or zeros if never seen)."""
    x = x.copy()
    idx = np.where(ok)[0]
    if len(idx) == 0:
        x[:] = 0.0
        return x
    near = idx[np.abs(np.arange(len(x))[:, None] - idx[None, :]).argmin(1)]
    x[~ok] = x[near[~ok]]
    return x


def _fill_nan_rows(x):
    """Per point, replace NaN frames by that point's median over the video."""
    x = x.copy()
    med = np.nanmedian(x, axis=0) if np.isfinite(x).any() else np.zeros(x.shape[1:])
    bad = ~np.isfinite(x)
    x[bad] = np.broadcast_to(med, x.shape)[bad]
    return x


def canonicalize(arr, max_gap=6):
    """One video (frames, 543, 3) -> dict of arrays in body coordinates, or None if unusable.

    shape    (L, 2, 21, 3)  hand shapes [signing hand, other hand], wrist at 0, wrist->middle knuckle = 1
    body     (L, 2, 21, 2)  the same points in body coordinates (x toward signing side, y down)
    present  (L, 2)         1 if MediaPipe saw that hand in that frame (after filling short gaps)
    refs     (L, 7, 2)      face / body reference points in body coordinates (REF_NAMES)
    """
    with np.errstate(all="ignore"):
        lh, rh, pose = arr[:, LH0:LH0 + 21], arr[:, RH0:RH0 + 21], arr[:, POSE0:POSE0 + 33]
        lh_ok, rh_ok = np.isfinite(lh[:, :, 0]).all(1), np.isfinite(rh[:, :, 0]).all(1)
        if lh_ok.sum() == 0 and rh_ok.sum() == 0:
            return None
        # The signing hand is the one MediaPipe sees most often. Left-handed signers sign with the left.
        dom_right = rh_ok.sum() >= lh_ok.sum()
        hands = [rh, lh] if dom_right else [lh, rh]
        oks = [rh_ok, lh_ok] if dom_right else [lh_ok, rh_ok]
        sh_dom, sh_oth = (POSE_RSH, POSE_LSH) if dom_right else (POSE_LSH, POSE_RSH)
        el_dom, el_oth = (POSE_REL, POSE_LEL) if dom_right else (POSE_LEL, POSE_REL)

        filled = [_fill_short_gaps(h, ok, max_gap) for h, ok in zip(hands, oks)]
        hands, oks = [f[0] for f in filled], [f[1] for f in filled]
        any_hand = oks[0] | oks[1]
        first, last = np.argmax(any_hand), len(any_hand) - np.argmax(any_hand[::-1])
        cut = slice(first, last)
        hands = [h[cut] for h in hands]
        oks = [ok[cut] for ok in oks]
        pose = pose[cut]
        face = arr[cut][:, [FACE_FOREHEAD, FACE_CHIN]]

        # Body frame: origin halfway between the shoulders, 1 unit = shoulder width (median over the video,
        # so the body frame stays still while the hands move).
        shd, sho = pose[:, sh_dom, :2], pose[:, sh_oth, :2]
        mid = np.nanmedian((shd + sho) / 2, axis=0)
        width = np.nanmedian(np.linalg.norm(shd - sho, axis=1))
        if not (np.all(np.isfinite(mid)) and np.isfinite(width) and width > 1e-3):
            return None
        # Flip x so the signing-hand shoulder is always at +x: left-handed signers and mirrored
        # cameras then look the same, and every signing hand has right-hand geometry.
        flip = np.sign(np.nanmedian(shd[:, 0] - mid[0])) or 1.0

        def to_body(p):
            out = (p[..., :2] - mid) / width
            out[..., 0] *= flip
            return out

        L = last - first
        shape = np.zeros((L, 2, 21, 3), np.float32)
        body = np.zeros((L, 2, 21, 2), np.float32)
        present = np.zeros((L, 2), np.float32)
        for k, (h, ok) in enumerate(zip(hands, oks)):
            present[:, k] = ok
            if not ok.any():
                continue
            h = _hold_nearest(h, ok)
            body[:, k] = to_body(h)
            p = h - h[:, :1]
            scale = np.linalg.norm(p[:, 9], axis=1)
            scale = np.where(scale > 1e-6, scale, np.nanmedian(scale[scale > 1e-6]) if (scale > 1e-6).any() else 1.0)
            p = p / scale[:, None, None]
            p[..., 0] *= flip
            shape[:, k] = p

        refs = np.stack([pose[:, POSE_NOSE], face[:, 1], face[:, 0], pose[:, sh_dom], pose[:, sh_oth],
                         pose[:, el_dom], pose[:, el_oth]], axis=1)
        refs = _fill_nan_rows(to_body(refs))
        return {"shape": shape, "body": body, "present": present, "refs": np.nan_to_num(refs).astype(np.float32),
                "dom_right": bool(dom_right), "n_frames": int(len(arr)), "n_kept": int(L),
                "dom_seen": float(present[:, DOM].mean())}


def resample(seq, n_frames):
    """Stretch or squeeze a video to n_frames by linear interpolation in time."""
    L = len(seq["present"])
    t = np.linspace(0, L - 1, n_frames)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, L - 1)
    w = (t - i0).astype(np.float32)
    out = {}
    for key in ("shape", "body", "present", "refs"):
        x = seq[key]
        ww = w.reshape(-1, *([1] * (x.ndim - 1)))
        out[key] = (x[i0] * (1 - ww) + x[i1] * ww).astype(np.float32)
    out["present"] = (out["present"] > 0.5).astype(np.float32)
    return out


GRU_FEATURE_GROUPS = [("signing hand shape", 63), ("other hand shape", 63), ("signing wrist + knuckle position", 4),
                      ("other wrist position", 2), ("nose, chin, forehead", 6), ("elbows", 4),
                      ("hands seen", 2), ("wrist speeds", 4)]
N_GRU_FEATURES = sum(n for _, n in GRU_FEATURE_GROUPS)   # 148


def gru_features(shape, body, present, refs):
    """Arrays for N videos of T frames -> (N, T, 148) float32. Missing hands are zeros (and 'hands seen' = 0)."""
    N, T = present.shape[:2]
    pres = present[..., None]
    dom_wrist, dom_knuckle = body[:, :, DOM, 0], body[:, :, DOM, 9]
    oth_wrist = body[:, :, OTHER, 0] * pres[:, :, OTHER]

    def speed(x):
        return np.diff(x, axis=1, prepend=x[:, :1])

    parts = [shape[:, :, DOM].reshape(N, T, 63),
             (shape[:, :, OTHER] * pres[:, :, OTHER, None]).reshape(N, T, 63),
             dom_wrist, dom_knuckle, oth_wrist,
             refs[:, :, :3].reshape(N, T, 6), refs[:, :, 5:7].reshape(N, T, 4),
             present, speed(dom_wrist), speed(oth_wrist)]
    return np.concatenate(parts, axis=-1).astype(np.float32)
