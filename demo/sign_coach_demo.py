#!/usr/bin/env python3
"""Sign Language Practice Coach: live webcam demo (Group 28).

Runs on a laptop with a webcam. Uses the models the notebooks saved in Drive:
  results/models/letter_classifier.joblib   (Notebook 2, MLP for letters)
  results/models/letter_feedback.joblib     (Notebook 3, per-part letter feedback)
  results/models/word_gru.pt                (Notebook 4, GRU for 25 word signs)
  results/models/word_feedback.joblib       (Notebook 5, DTW per-part word feedback)
  code/*.py                                 (the notebooks' code: hand_features, feedback_rules,
                                             word_data, word_model, word_feedback)

Two modes:
  LETTER  hold a letter and press SPACE. Shows the letter it sees and, for the letter you are
          practising, per-finger feedback such as "Bend your ring finger more".
  WORD    press SPACE, wait for the countdown, sign for ~2.5 s. Shows the recognized word and
          feedback for each part (handshape, palm orientation, location, movement).

Keys (in the video window):
  TAB          switch LETTER / WORD mode (or 1 = letter, 2 = word)
  SPACE        check the letter / record a word
  A-Z          (letter mode) the letter you are practising
  , and .      (word mode) previous / next word you are practising
  0 or DELETE  no target: check against whatever the model recognizes
  ESC          quit

Without a webcam (for testing, or for your team's mistake videos):
  python sign_coach_demo.py --video clip.mp4 --target mom
  python sign_coach_demo.py --image photo.jpg --target A
"""
import argparse
import csv
import glob
import json
import os
import sys
import textwrap
import time
import urllib.request
import warnings

import numpy as np
import cv2

HAND_TASK_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
                 "float16/latest/hand_landmarker.task")
HOLISTIC_TASK_URL = ("https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
                     "holistic_landmarker/float16/latest/holistic_landmarker.task")
warnings.filterwarnings("ignore", message=".*Trying to unpickle estimator.*")   # models saved with sklearn 1.6.1
TRIM_REST = 0.6         # Notebook 11: cut start/end frames where the signing hand rests low (Kaggle clips start with the hand up)
DEFAULT_ASPECT = 1.29   # Kaggle word videos look 1.29x taller than wide (Notebook 6); used if its JSON is missing
FACE0, LH0, POSE0, RH0 = 0, 468, 489, 522

HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
POSE_LINKS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]


# ----------------------------------------------------------------------------- finding files
def find_project(arg):
    """The folder that holds code/ and results/models/ (a copy of the Drive project folder)."""
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [arg, os.environ.get("SIGN_COACH_PROJECT"), here, os.getcwd(), os.path.dirname(here)]
    cands += sorted(glob.glob(os.path.expanduser(
        "~/Library/CloudStorage/GoogleDrive-*/My Drive/Machine Learning Project")))
    cands += [os.path.expanduser("~/Google Drive/My Drive/Machine Learning Project")]
    for c in cands:
        if c and os.path.isdir(os.path.join(c, "code")) and os.path.isdir(os.path.join(c, "results", "models")):
            return os.path.abspath(c)
    sys.exit("Can't find the project folder (one with code/ and results/models/ inside).\n"
             "Pass it with --project \"/path/to/Machine Learning Project\" (see README).")


def mediapipe_model(project, name, url):
    """MediaPipe model file: use the project's data/ copy if there is one, else download once."""
    for p in (os.path.join(project, "data", name),
              os.path.join(os.path.dirname(os.path.abspath(__file__)), "mp_models", name)):
        if os.path.exists(p):
            return p
    os.makedirs(os.path.dirname(p), exist_ok=True)
    print(f"Downloading {name} (one time) ...")
    urllib.request.urlretrieve(url, p)
    return p


def ascii_text(s):
    return (str(s).replace("°", " deg").replace("–", "-").replace("—", "-").replace("’", "'")
            .encode("ascii", "replace").decode())


# ----------------------------------------------------------------------------- the coach
class Coach:
    """Loads every saved model once; turns landmarks into predictions and feedback."""

    def __init__(self, project, hand="auto", letter_models="team", trim_rest=TRIM_REST):
        sys.path.insert(0, os.path.join(project, "code"))
        import joblib
        import feedback_rules as fr
        import word_data as wd
        import word_model as wm
        import word_feedback as wf
        self.fr, self.wd, self.wm, self.wf = fr, wd, wm, wf
        self.hand = hand
        self.trim_rest = trim_rest
        models = os.path.join(project, "results", "models")

        def need(f):
            p = os.path.join(models, f)
            if not os.path.exists(p):
                print(f"  (missing {p})")
            return p if os.path.exists(p) else None

        # Notebook 3c's team-learned letter models (Kaggle + team photos) if they exist, else Notebooks 2/3's
        suffix = "_team" if letter_models == "team" and os.path.exists(
            os.path.join(models, "letter_classifier_team.joblib")) else ""
        p = need(f"letter_classifier{suffix}.joblib")
        self.letter_clf = joblib.load(p) if p else None
        p = need(f"letter_feedback{suffix}.joblib") or (need("letter_feedback.joblib") if suffix else None)
        self.letter_fb = joblib.load(p) if p else None
        self.letter_source = "team-learned (Notebook 3c)" if suffix else "Kaggle only (Notebooks 2-3)"
        p = need("word_gru.pt")
        self.word_gru, self.word_bundle = wm.load_word_model(p) if p else (None, None)
        p = need("word_feedback.joblib")
        self.word_fb = joblib.load(p) if p else None
        self.letters = list(self.letter_clf["classes"]) if self.letter_clf else list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        self.signs = list(self.word_bundle["signs"]) if self.word_bundle else []

        self.aspect = DEFAULT_ASPECT
        for f in sorted(glob.glob(os.path.join(project, "results", "external", "asl_citizen_metrics_*.json"))):
            try:
                self.aspect = float(json.load(open(f))["shape_target_h_over_w"])
            except Exception:
                pass
        print(f"Letter models: {self.letter_source}")
        print(f"Letters: {'ok' if self.letter_clf else 'NO classifier'} / {'ok' if self.letter_fb else 'NO feedback'}   "
              f"Words: {'ok' if self.word_gru else 'NO GRU'} / {'ok' if self.word_fb else 'NO feedback'}   "
              f"({len(self.signs)} signs, aspect fix {self.aspect:.2f})")

    # ---------------- letters
    @staticmethod
    def normalize_hand(p, w, h):
        """Same as Notebooks 1/2b: pixels, wrist at the origin, wrist -> middle knuckle = 1."""
        p = np.asarray(p, np.float64).copy()
        p[:, 0] *= w
        p[:, 1] *= h
        p[:, 2] *= w
        p -= p[0]
        s = np.linalg.norm(p[9])
        return None if s < 1e-8 else (p / s).astype(np.float32)

    def _mirror(self, handedness):
        if self.hand == "right":
            return False
        if self.hand == "left":
            return True
        return bool(self.letter_clf.get("mirror_left", True)) and handedness == "Left"

    def letter_scores(self, norm_pts, handedness):
        """One or more normalized hands -> (probabilities averaged over frames, the hands as the models see them)."""
        P = np.stack(norm_pts).astype(np.float32)
        if self._mirror(handedness):
            P[:, :, 0] *= -1
        proba = self.letter_clf["model"].predict_proba(P.reshape(len(P), 63)).mean(0)
        return proba, P

    def check_letter(self, norm_pts, handedness_list, target=None):
        if self.letter_clf is None:
            return {"error": "letter_classifier.joblib not found"}
        handed = max(set(handedness_list), key=handedness_list.count) if handedness_list else "Right"
        proba, P = self.letter_scores(norm_pts, handed)
        top = np.argsort(-proba)[:3]
        top3 = [(self.letters[i], float(proba[i])) for i in top]
        intended = target or top3[0][0]
        out = {"mode": "letter", "target": target, "intended": intended, "top3": top3,
               "recognized": top3[0][0], "handedness": handed, "frames": len(P)}
        if self.letter_fb is not None and intended in self.letter_fb["model"]["letters"]:
            hand = np.median(P, axis=0)          # median over the captured frames = steadier
            d = self.fr.diagnose(hand, intended, self.letter_fb)
            out.update(ok=d["ok"], messages=d["messages"], note=d["note"],
                       parts=sorted({f["part"] for f in d["flags"]}) if not d["ok"] else [])
        return out

    # ---------------- words
    def match_aspect(self, arr, hw):
        """Notebook 6: rescale y so the body has the Kaggle videos' proportions."""
        h, w = hw
        out = arr.copy()
        out[..., 1] = 0.5 + (out[..., 1] - 0.5) * (h / w) / self.aspect
        return out

    def check_word(self, arr, hw, target=None):
        """arr: (frames, 543, 3) Holistic points like the Kaggle data; hw: (H, W) of the frames."""
        if self.word_gru is None:
            return {"error": "word_gru.pt not found"}
        wd, wf, b = self.wd, self.wf, self.word_bundle
        a = self.match_aspect(arr, hw)
        s = wd.canonicalize(a, b.get("max_gap", 6))
        if s is not None and self.trim_rest is not None:
            s = trim_rest(s, self.trim_rest)
        if s is None or s["n_kept"] < 4:
            return {"mode": "word", "target": target,
                    "error": "No hand (or no shoulders) seen. Stand back so your upper body and hands are in view."}
        seq = wd.resample(s, b["n_frames"])
        X = wd.gru_features(seq["shape"][None], seq["body"][None], seq["present"][None], seq["refs"][None])
        proba = self.wm.predict_proba(self.word_gru, X, b["feat_mean"], b["feat_std"])[0]
        top = np.argsort(-proba)[:3]
        top3 = [(self.signs[i], float(proba[i])) for i in top]
        intended = target or top3[0][0]
        out = {"mode": "word", "target": target, "intended": intended, "top3": top3, "recognized": top3[0][0],
               "frames": int(len(arr)), "hand_seen": float(s["dom_seen"]),
               "two_hands": float(seq["present"][:, 1].mean())}
        if s["dom_seen"] < 0.5:
            out["warning"] = "Your signing hand was lost in many frames; feedback may be off."
        if self.word_fb is not None and intended in self.word_fb["model"]["per_sign"]:
            F, C, R = wf.describe(seq["shape"][:, 0], seq["body"][:, 0], seq["present"][:, 1], self.word_fb["palm_sign"])
            e = wf.explain(F, C, R, intended, self.word_fb["model"], refs=seq["refs"].mean(0))
            # coach code version 4: status "unsupported" = two-handed version the coach can't assess (ok is None)
            out.update(ok=e["ok"], messages=e["messages"], parts=e["parts"],
                       status=e.get("status", "ok" if e["ok"] else "flagged"))
        return out


def trim_rest(seq, max_low=0.6, min_frames=4, dom=0, center=(0, 5, 9, 13, 17)):
    """Notebook 11: cut frames at the START and END where the signing hand hangs lower than max_low shoulder
    widths below the shoulders (resting before / after the sign). Middle frames are never cut."""
    y = seq["body"][:, dom][:, list(center)].mean(1)[:, 1]
    up = np.where((y <= max_low) & (seq["present"][:, dom] > 0))[0]
    if len(up) < min_frames:
        return seq
    a, b = int(up[0]), int(up[-1]) + 1
    out = dict(seq)
    for k in ("shape", "body", "present", "refs"):
        out[k] = seq[k][a:b]
    out["n_kept"] = b - a
    out["dom_seen"] = float(out["present"][:, dom].mean())
    return out


# ----------------------------------------------------------------------------- MediaPipe
class Landmarkers:
    def __init__(self, project):
        import mediapipe as mp
        from mediapipe.tasks.python import vision, BaseOptions
        self.mp = mp
        hand = mediapipe_model(project, "hand_landmarker.task", HAND_TASK_URL)
        holi = mediapipe_model(project, "holistic_landmarker.task", HOLISTIC_TASK_URL)
        self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=hand), running_mode=vision.RunningMode.VIDEO, num_hands=1,
            min_hand_detection_confidence=0.5, min_tracking_confidence=0.5))
        self.holistic = vision.HolisticLandmarker.create_from_options(vision.HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=holi), running_mode=vision.RunningMode.VIDEO))
        self._image_hand = (vision, BaseOptions, hand)
        self.last_ts = {"hand": -1, "holistic": -1}

    def close(self):
        for m in (self.hand, self.holistic):
            try:
                m.close()
            except Exception:
                pass

    def _ts(self, which, ts_ms):
        ts = max(int(ts_ms), self.last_ts[which] + 1)     # VIDEO mode needs strictly increasing times
        self.last_ts[which] = ts
        return ts

    def _img(self, rgb):
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    def hand_points(self, rgb, ts_ms):
        """-> (21x3 normalized image points, 'Left'/'Right') or (None, None)."""
        r = self.hand.detect_for_video(self._img(rgb), self._ts("hand", ts_ms))
        if not r.hand_landmarks:
            return None, None
        pts = np.array([[p.x, p.y, p.z] for p in r.hand_landmarks[0]], np.float32)
        return pts, r.handedness[0][0].category_name

    def hand_points_image(self, rgb, pad=0.2):
        """A single photo, exactly like Notebook 2b (20% border, IMAGE mode)."""
        vision, BaseOptions, path = self._image_hand
        h, w = rgb.shape[:2]
        ph, pw = int(h * pad), int(w * pad)
        padded = cv2.copyMakeBorder(rgb, ph, ph, pw, pw, cv2.BORDER_REPLICATE)
        H, W = padded.shape[:2]
        for conf in (0.5, 0.3):
            with vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=path), running_mode=vision.RunningMode.IMAGE,
                    num_hands=1, min_hand_detection_confidence=conf)) as lm:
                r = lm.detect(self._img(padded))
            if r.hand_landmarks:
                pts = np.array([[p.x, p.y, p.z] for p in r.hand_landmarks[0]], np.float32)
                pts[:, 0] = (pts[:, 0] * W - pw) / w
                pts[:, 1] = (pts[:, 1] * H - ph) / h
                pts[:, 2] = pts[:, 2] * W / w
                return pts, r.handedness[0][0].category_name
        return None, None

    def holistic_frame(self, rgb, ts_ms):
        """-> (543, 3) array in the Kaggle layout (NaN = not found)."""
        r = self.holistic.detect_for_video(self._img(rgb), self._ts("holistic", ts_ms))
        arr = np.full((543, 3), np.nan, np.float32)
        for start, lms, n in ((FACE0, r.face_landmarks, 468), (LH0, r.left_hand_landmarks, 21),
                              (POSE0, r.pose_landmarks, 33), (RH0, r.right_hand_landmarks, 21)):
            if lms and isinstance(lms[0], list):
                lms = lms[0]
            if lms:
                pts = np.array([[p.x, p.y, p.z] for p in lms[:n]], np.float32)
                arr[start:start + len(pts)] = pts
        return arr


def video_to_points(lm, path, max_side=640):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, hw, t = [], None, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        fr = resize_max(fr, max_side)
        hw = fr.shape[:2]
        frames.append(lm.holistic_frame(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), t * 1000.0 / fps))
        t += 1
    cap.release()
    return (np.stack(frames), hw) if frames else (None, None)


def resize_max(img, max_side):
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img
    s = max_side / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------- results as text
def result_lines(res):
    """-> list of (text, color, scale) for the side panel and the terminal."""
    G, R, Y, W, D = (80, 200, 80), (60, 60, 230), (0, 200, 230), (235, 235, 235), (170, 170, 170)
    if res is None:
        return []
    if "error" in res:
        return [(res["error"], R, 0.55)]
    L = []
    what = "Letter" if res["mode"] == "letter" else "Sign"
    L.append((f"{what} I see: {res['recognized'].upper()}  ({res['top3'][0][1]:.0%})", W, 0.75))
    L.append(("Top 3: " + ",  ".join(f"{n} {p:.0%}" for n, p in res["top3"]), D, 0.5))
    if res.get("target"):
        hit = res["recognized"] == res["target"]
        L.append((f"Practising: {res['target'].upper()}  ->  " + ("recognized" if hit else "recognized as something else"),
                  G if hit else Y, 0.55))
    else:
        L.append((f"(no target set: checking it as {res['intended'].upper()})", D, 0.5))
    if res.get("warning"):
        L.append((res["warning"], Y, 0.5))
    if "ok" in res:
        if res.get("status") == "unsupported":
            for m in res["messages"]:
                L.append((m, Y, 0.55))
        elif res["ok"]:
            L.append((f"Looks right for {res['intended'].upper()}!", G, 0.7))
        else:
            L.append(("Check: " + ", ".join(res["parts"]), R, 0.6))
            for m in res["messages"]:
                tip, _, detail = m.partition(" [")
                L.append(("- " + tip, W, 0.55))
                if detail:
                    L.append(("   [" + detail, D, 0.42))
        if res.get("note"):
            L.append((res["note"], D, 0.45))
    else:
        L.append((f"(no feedback model for {res['intended']})", D, 0.5))
    return L


def print_result(res):
    for text, _, _ in result_lines(res):
        print(ascii_text(text))


# ----------------------------------------------------------------------------- drawing
def draw_points(img, pts, links, color, r=3):
    h, w = img.shape[:2]
    ok = np.isfinite(pts[:, 0])
    xy = np.stack([pts[:, 0] * w, pts[:, 1] * h], 1)
    for a, b in links:
        if ok[a] and ok[b]:
            cv2.line(img, tuple(map(int, xy[a])), tuple(map(int, xy[b])), color, 2, cv2.LINE_AA)
    for i in np.where(ok)[0]:
        cv2.circle(img, tuple(map(int, xy[i])), r, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(map(int, xy[i])), r, color, 1, cv2.LINE_AA)


def draw_holistic(img, arr):
    draw_points(img, arr[POSE0:POSE0 + 33], POSE_LINKS, (200, 160, 60), 3)
    draw_points(img, arr[LH0:LH0 + 21], HAND_LINKS, (60, 200, 255), 3)
    draw_points(img, arr[RH0:RH0 + 21], HAND_LINKS, (80, 220, 80), 3)
    for i in (10, 152):
        draw_points(img, arr[i:i + 1], [], (200, 200, 200), 3)


def put(img, text, x, y, scale=0.55, color=(235, 235, 235), thick=1):
    cv2.putText(img, ascii_text(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def panel(h, width, state):
    p = np.full((h, width, 3), 32, np.uint8)
    x, y = 16, 34
    put(p, "SIGN PRACTICE COACH", x, y, 0.7, (255, 255, 255), 2)
    y += 30
    mode = state["mode"]
    put(p, f"Mode: {'LETTER (photo-style)' if mode == 'letter' else 'WORD (2-3 s video)'}", x, y, 0.6, (0, 200, 230), 1)
    y += 26
    tgt = state["target_letter"] if mode == "letter" else state["target_word"]
    put(p, f"Practising: {tgt.upper() if tgt else 'anything (auto)'}", x, y, 0.6)
    y += 22
    if mode == "letter":
        put(p, "A-Z choose letter   0 = auto", x, y, 0.45, (170, 170, 170))
        y += 18
        put(p, "SPACE = check the letter you hold", x, y, 0.45, (170, 170, 170))
    else:
        put(p, ", . choose word   0 = auto", x, y, 0.45, (170, 170, 170))
        y += 18
        put(p, "SPACE = record (countdown, then sign)", x, y, 0.45, (170, 170, 170))
    y += 18
    put(p, "TAB = switch mode   ESC = quit", x, y, 0.45, (170, 170, 170))
    y += 16
    cv2.line(p, (x, y), (width - x, y), (90, 90, 90), 1)
    y += 30
    if state.get("live"):
        put(p, state["live"], x, y, 0.55, (170, 170, 170))
        y += 30
    chars = max(20, int((width - 2 * x) / 9.5))
    for text, color, scale in result_lines(state.get("result")):
        n = max(16, int(chars * 0.55 / scale))
        for i, line in enumerate(textwrap.wrap(ascii_text(text), n) or [""]):
            put(p, line if i == 0 else "  " + line, x, y, scale, color, 2 if scale >= 0.7 else 1)
            y += int(34 * scale) + 6
            if y > h - 10:
                return p
        y += 4
    return p


# ----------------------------------------------------------------------------- saving attempts
def save_attempt(save_dir, res, **arrays):
    if not save_dir or "top3" not in res:
        return
    os.makedirs(save_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    name = f"{stamp}_{res.get('mode', 'x')}_{res.get('target') or 'auto'}"
    np.savez_compressed(os.path.join(save_dir, name + ".npz"), **arrays)
    res["_name"] = name
    log = os.path.join(save_dir, "attempts_log.csv")
    new = not os.path.exists(log)
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["file", "mode", "target", "recognized", "confidence", "ok", "parts", "messages"])
        w.writerow([name + ".npz", res.get("mode"), res.get("target") or "", res.get("recognized", ""),
                    f"{res['top3'][0][1]:.3f}" if "top3" in res else "", res.get("ok", ""),
                    "; ".join(res.get("parts", [])), " | ".join(res.get("messages", []))])


# ----------------------------------------------------------------------------- live app
def open_camera(index, width, height):
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    ok, frame = cap.read()
    if not ok:
        sys.exit(f"Can't read camera {index}. On a Mac: System Settings > Privacy & Security > Camera, allow your "
                 "Terminal app, then run again. Try --camera 1 if you have more than one camera.")
    return cap


def run_live(args, coach, lm):
    cap = open_camera(args.camera, args.width, args.height)
    win = "Sign Practice Coach"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    state = {"mode": "letter", "target_letter": None, "target_word": None, "result": None, "live": ""}
    phase, phase_t, rec, letter_buf = "idle", 0.0, [], []
    t0, fps, last = time.monotonic(), 0.0, time.monotonic()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)                 # mirror view: easier to sign in front of
        small = resize_max(frame, args.process_size)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        hw = small.shape[:2]
        now = time.monotonic()
        ts = (now - t0) * 1000.0
        view = frame.copy()

        if state["mode"] == "letter":
            pts, handed = lm.hand_points(rgb, ts)
            if pts is not None:
                draw_points(view, pts, HAND_LINKS, (80, 220, 80), 4)
                norm = coach.normalize_hand(pts, hw[1], hw[0])
                if norm is not None and coach.letter_clf is not None:
                    proba, _ = coach.letter_scores([norm], handed)
                    i = int(np.argmax(proba))
                    state["live"] = f"Live: {coach.letters[i]} ({proba[i]:.0%})"
                    if phase == "letter_capture":
                        letter_buf.append((norm, handed))
            else:
                state["live"] = "Live: no hand in view"
            if phase == "letter_capture" and now - phase_t >= args.letter_seconds:
                phase = "idle"
                if letter_buf:
                    res = coach.check_letter([b[0] for b in letter_buf], [b[1] for b in letter_buf],
                                             state["target_letter"])
                    save_attempt(args.save_dir, res, points=np.stack([b[0] for b in letter_buf]))
                else:
                    res = {"mode": "letter", "error": "No hand seen. Hold your hand up, inside the picture."}
                state["result"] = res
                print_result(res)
                print("-" * 50)
        else:
            arr = lm.holistic_frame(rgb, ts)
            draw_holistic(view, arr)
            state["live"] = ""
            if phase == "countdown":
                left = args.countdown - (now - phase_t)
                if left <= 0:
                    phase, phase_t, rec = "record", now, []
                else:
                    put(view, str(int(np.ceil(left))), view.shape[1] // 2 - 30, view.shape[0] // 2, 4.0, (0, 200, 255), 8)
            if phase == "record":
                rec.append(arr)
                frac = (now - phase_t) / args.record_seconds
                cv2.rectangle(view, (0, 0), (int(view.shape[1] * min(frac, 1)), 14), (40, 40, 230), -1)
                put(view, "REC - sign now", 20, 50, 1.0, (40, 40, 230), 2)
                if frac >= 1:
                    phase = "idle"
                    a = np.stack(rec)
                    res = coach.check_word(a, hw, state["target_word"])
                    save_attempt(args.save_dir, res, points=a, hw=np.array(hw))
                    state["result"] = res
                    print_result(res)
                    print(f"({len(rec)} frames in {args.record_seconds:.1f} s)")
                    print("-" * 50)

        fps = 0.9 * fps + 0.1 / max(now - last, 1e-3)
        last = now
        put(view, f"{fps:4.1f} fps", view.shape[1] - 120, view.shape[0] - 15, 0.5, (200, 200, 200))
        if phase == "letter_capture":
            put(view, "Hold still...", 20, 50, 1.0, (0, 200, 255), 2)
        out = np.hstack([view, panel(view.shape[0], args.panel_width, state)])
        cv2.imshow(win, out)
        res = state.get("result")
        if res and res.get("_name") and args.save_dir and not res.get("_shot"):
            # one picture of the whole window per result, for the slides
            res["_shot"] = True
            cv2.imwrite(os.path.join(args.save_dir, res["_name"] + ".png"), out)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == 255 or phase != "idle":
            continue
        if key == 9 or key in (ord("1"), ord("2")):
            state["mode"] = ("word" if state["mode"] == "letter" else "letter") if key == 9 else \
                ("letter" if key == ord("1") else "word")
            state["result"], state["live"] = None, ""
        elif key == 32:
            if state["mode"] == "letter":
                phase, phase_t, letter_buf = "letter_capture", now, []
            else:
                phase, phase_t = "countdown", now
        elif key in (ord("0"), 8, 127):
            state["target_letter" if state["mode"] == "letter" else "target_word"] = None
        elif state["mode"] == "letter" and chr(key).isalpha():
            L = chr(key).upper()
            state["target_letter"] = L if L in coach.letters else None
        elif state["mode"] == "word" and key in (ord(","), ord("."), ord("["), ord("]")) and coach.signs:
            step = 1 if key in (ord("."), ord("]")) else -1
            cur = state["target_word"]
            i = coach.signs.index(cur) if cur in coach.signs else (-1 if step == 1 else 0)
            state["target_word"] = coach.signs[(i + step) % len(coach.signs)]
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Live webcam demo of the Sign Language Practice Coach")
    ap.add_argument("--project", help="folder with code/ and results/models/ (copy of the Drive project folder)")
    ap.add_argument("--camera", type=int, default=0, help="camera number (try 1 if 0 is the wrong camera)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--process-size", type=int, default=640, help="longest side of the frame given to MediaPipe")
    ap.add_argument("--panel-width", type=int, default=520)
    ap.add_argument("--record-seconds", type=float, default=2.5, help="how long a word is recorded")
    ap.add_argument("--countdown", type=float, default=2.0, help="seconds of countdown before recording")
    ap.add_argument("--letter-seconds", type=float, default=0.5, help="how long a letter is held for one check")
    ap.add_argument("--hand", choices=["auto", "right", "left"], default="auto",
                    help="letters: your signing hand (auto = trust MediaPipe, like the notebooks)")
    ap.add_argument("--save-dir", default="demo_attempts",
                    help="saves each attempt's points, a screenshot and a CSV log ('' = off)")
    ap.add_argument("--letter-models", choices=["team", "original"], default="team",
                    help="team = Notebook 3c's models (Kaggle + team photos, default); original = Notebooks 2-3")
    ap.add_argument("--no-trim", action="store_true", help="words: keep the resting frames at the start/end")
    ap.add_argument("--video", help="check one word-sign video file instead of the webcam")
    ap.add_argument("--image", help="check one letter photo instead of the webcam")
    ap.add_argument("--target", help="with --video / --image: the sign or letter you meant")
    args = ap.parse_args()

    project = find_project(args.project)
    print("Project folder:", project)
    coach = Coach(project, args.hand, args.letter_models, None if args.no_trim else TRIM_REST)
    lm = Landmarkers(project)

    try:
        run(args, coach, lm)
    finally:
        lm.close()


def run(args, coach, lm):
    if args.video:
        arr, hw = video_to_points(lm, args.video)
        if arr is None:
            sys.exit(f"Can't read video {args.video}")
        res = coach.check_word(arr, hw, args.target)
        print_result(res)
        print(json.dumps({k: v for k, v in res.items() if k != "messages"}, default=str))
        return
    if args.image:
        bgr = cv2.imread(args.image)
        if bgr is None:
            sys.exit(f"Can't read image {args.image}")
        pts, handed = lm.hand_points_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if pts is None:
            sys.exit("No hand found in the photo.")
        norm = coach.normalize_hand(pts, bgr.shape[1], bgr.shape[0])
        res = coach.check_letter([norm], [handed], args.target.upper() if args.target else None)
        print_result(res)
        return
    run_live(args, coach, lm)


if __name__ == "__main__":
    main()
