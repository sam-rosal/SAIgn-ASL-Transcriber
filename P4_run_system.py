"""
P4_run_system.py -- the live SAIgn app: reads the webcam, recognises signs and facial expressions, shows them.

Start this file to use the app (after P4_setup_db.py and P4_train_model.py have been run once).

Every webcam frame goes through these steps:
  1. MediaPipe Holistic finds the body, hand and face points in the frame.
  2. The body/hand points become one 154-number feature vector (the same code training used, imported from
     P4_extract_features.py) and are added to a rolling window holding the last CAPTURE_WINDOW_SEC seconds.
  3. Every PREDICT_EVERY_N_FRAMES frames (while hands are visible) the window is prepared exactly like a training
     clip and given to the trained model, which answers "which sign, and how sure am I?".
  4. A vote over the last few predictions (debounce) confirms a sign only when most of them agree, so the
     on-screen word doesn't flicker between guesses.
  5. The face points are compared with YOUR neutral face (measured during the first second) to decide the
     emotion, using the combination rules in EMOTION_RULES.
  6. P4_ui.py draws the camera picture with the sign, confidence and emotion on top.

Keys: R = recalibrate the neutral face, C = clear text, Esc/Q = back to the menu (see P4_ui.py for all).
"""
import json
import os
import sqlite3
import sys
import time
from collections import deque, Counter
# deque = list with a maximum length that drops its oldest items; Counter counts votes.
import cv2
import numpy as np
from keras.models import load_model
import mediapipe as mp

# --- System & Path Configurations ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:  # make the sibling P4_extract_features.py importable from any working dir
    sys.path.insert(0, SCRIPT_DIR)

# Live inference MUST preprocess its rolling frame window exactly the way training preprocessed clips,
# or the model sees a systematically different encoding at inference time than it was trained on
# (this silently hurt accuracy on low-motion/static signs before). Importing the same functions
# training uses, instead of a separate hand-reimplementation, makes that drift impossible. The same goes for
# the per-frame landmark layout (extract_frame_landmarks).
from P4_extract_features import (  # noqa: E402
    extract_frame_landmarks,
    preprocess_sequence,
    TARGET_FRAMES,
    FEATURE_DIM,
    FEATURE_VERSION,
)

# The user interface lives in its own module (P4_ui.py) so it can be restyled/previewed independently.
from P4_ui import (  # noqa: E402
    LiveScreen,
    UNCERTAIN_TEXT,
    WAITING_TEXT,
    is_window_closed,
    show_main_menu,
)

# ==============================================================================
# PATHS & SYSTEM CONFIGURATION
# ==============================================================================
DB_PATH = os.path.join(SCRIPT_DIR, 'saign_vision.db')
MODEL_PATH = os.path.join(SCRIPT_DIR, 'asl_model.keras')
CLASSES_PATH = os.path.join(SCRIPT_DIR, 'classes.json')

# Settings you can tune are below; each line says what it does.
SEQUENCE_LENGTH = TARGET_FRAMES          # kept in sync with P4_extract_features.py by import, not by copy
EXPECTED_FEATURE_DIM = FEATURE_DIM       # ditto
# Live capture window, in SECONDS (not frames): the model always sees about the last 2.5 s of signing, whatever
# the frame rate. MS-ASL clips of your signs mostly last 2-3 s, so longer signs ("welcome", "thank you") now fit
# in the window whole instead of being cut off -- a 45-frame window was only 1.5 s on a fast machine.
CAPTURE_WINDOW_SEC = 2.5
MIN_WINDOW_FRAMES = 12          # don't predict until at least this many frames are in the window
EXPRESSION_SEED_VERSION = 3  # Must match P4_setup_db.py. v3 = thresholds are CHANGES from your own neutral face.

CAMERA_INDEX = 0          # 0 = built-in/default webcam; try 1, 2... for an external camera
CAMERA_SIZE = (640, 480)  # requested webcam resolution: plenty for MediaPipe, far less work than 1080p
PREDICT_EVERY_N_FRAMES = 2  # run the sign model on every 2nd frame (the vote below smooths the result anyway)

# Votes over the latest predictions. With a prediction every 2nd frame, 4 of 6 votes spans about the same time
# as the old 5 of 8 every frame, so signs don't take longer to confirm.
DEBOUNCE_WINDOW_SIZE = 6
DEBOUNCE_CONSENSUS_COUNT = 4
VOTE_CLEAR_NO_HAND_FRAMES = 5   # Flush stale vote history after ~0.17s without hands
NO_HAND_RESET_FRAMES = 15       # Reset active sign HUD after ~0.5s with no hands visible

# Emotion "confidence" (drives the Emotion text colour). Expressions come from geometric thresholds, not a model,
# so confidence is derived from how far the measurement is past its threshold, relative to the threshold:
# just past it -> 0% (red), EXPRESSION_FULL_MARGIN beyond it -> 100% (green).
EXPRESSION_FULL_MARGIN = 0.5
EXPRESSION_SMOOTHING = 0.3      # per-frame blend toward the new value (0..1); lower = steadier colours

# Neutral-face calibration. Faces (and laptop camera angles) differ too much for fixed thresholds -- a resting
# face could read as "Confused". So the first EXPRESSION_CALIBRATION_FRAMES frames with a visible face are taken as
# YOUR neutral face, and expressions are detected as changes from it. The Emotion card's Recalibrate button (or R)
# measures it again.
EXPRESSION_CALIBRATION_FRAMES = 30
EXPRESSION_BASELINE_DRIFT = 0.02   # while the face reads Neutral, the baseline slowly follows small posture changes
EXPRESSION_ON_FRAMES = 4           # a label must hold this many frames before it shows (ignores blinks/jitter)
EXPRESSION_OFF_FRAMES = 6          # ...and stays this many frames after it stops (no flicker)
CALIBRATING_TEXT = "Calibrating - keep a neutral face"

# ==============================================================================
# HELPER FUNCTIONS: DATABASE, LABELS & SIGNAL PROCESSING
# ==============================================================================
def load_trained_classes():
    """
    Loads the frozen class index array saved during training (classes.json),
    falling back to alphabetical unique labels from SQLite if classes.json is missing.
    """
    # classes.json is written next to the model by P4_train_model.py, so it always matches the model.
    if os.path.exists(CLASSES_PATH):
        try:
            with open(CLASSES_PATH, 'r', encoding='utf-8') as f:
                classes = json.load(f)
                if isinstance(classes, list) and classes:
                    return [str(c) for c in classes]
        except (json.JSONDecodeError, OSError) as e:
            print(f"[WARN] Could not parse {CLASSES_PATH} ({e}). Falling back to SQLite...")

    if os.path.exists(DB_PATH):
        conn = sqlite3.connect(DB_PATH, timeout=30.0)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT DISTINCT label FROM training_dataset WHERE label IS NOT NULL ORDER BY label ASC;")
            rows = cursor.fetchall()
            if rows:
                return [row[0] for row in rows]
        except sqlite3.OperationalError:
            pass
        finally:
            conn.close()

    return []


def read_expression_thresholds(cursor):
    """
    Reads the emotion thresholds from the expression_thresholds table. Returns {} if the table is missing/empty,
    or if it holds values from an older P4_setup_db.py (raw image-fraction units, incompatible with the
    ratio-based metrics in detect_expressions).
    """
    thresholds = {}
    try:
        cursor.execute("SELECT blendshape_name, display_name, activation_threshold FROM expression_thresholds;")
        # Build {internal name: {'display_name': ..., 'threshold': ...}}, skipping rows with bad values.
        for blendshape, display_name, threshold in cursor.fetchall():
            if not blendshape or threshold is None:
                continue
            try:
                parsed_threshold = float(threshold)
            except (TypeError, ValueError):
                continue
            thresholds[blendshape] = {
                'display_name': display_name or blendshape,
                'threshold': parsed_threshold
            }
    except sqlite3.OperationalError:
        return {}

    try:
        # Thresholds from an older seed version are measured in different units, so they're ignored (and replaced).
        row = cursor.execute("SELECT value FROM app_meta WHERE key = 'expression_seed_version';").fetchone()
        seed_version = int(row[0]) if row and str(row[0]).strip().isdigit() else 0
    except sqlite3.OperationalError:
        seed_version = 0
    if thresholds and seed_version < EXPRESSION_SEED_VERSION:
        return {}
    return thresholds


def install_default_expression_thresholds(conn):
    """
    Emotion detection needs the thresholds P4_setup_db.py seeds. If they are missing (setup never run on this
    database) or in the old format, install the defaults now instead of leaving the Emotion card on
    'Not configured'. Uses P4_setup_db.py's own seeding, which never overwrites thresholds you tuned yourself.
    """
    try:
        from P4_setup_db import seed_expression_thresholds
    except Exception as e:  # P4_setup_db.py missing or broken
        print(f"[WARN] Could not load default expression thresholds from P4_setup_db.py ({e}). "
              "Emotion detection stays off.")
        return False
    try:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS expression_thresholds (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                blendshape_name TEXT UNIQUE NOT NULL,
                display_name TEXT NOT NULL,
                activation_threshold REAL NOT NULL
            );""")
        seed_expression_thresholds(cursor, force=False)
        conn.commit()
        return True
    except sqlite3.Error as e:
        print(f"[WARN] Could not install default expression thresholds ({e}). Emotion detection stays off.")
        return False


def load_db_cache():
    """
    Loads display name mappings, confidence thresholds, and facial expression
    thresholds from SQLite (installing the default expression thresholds if there are none).
    """
    trained_labels = load_trained_classes()
    gesture_cache = {}
    expression_thresholds = {}

    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    try:
        cursor = conn.cursor()

        try:
            # Per sign: the name shown on screen and the minimum confidence needed to show it (default 40%).
            cursor.execute("SELECT raw_label, display_name, min_score FROM gesture_mappings;")
            for raw_label, display_name, min_score in cursor.fetchall():
                if not raw_label:
                    continue
                try:
                    parsed_min_score = float(min_score) if min_score is not None else 0.40
                except (TypeError, ValueError):
                    parsed_min_score = 0.40
                gesture_cache[raw_label] = {
                    'display_name': display_name or raw_label.replace('_', ' ').title(),
                    'min_score': parsed_min_score
                }
        except sqlite3.OperationalError:
            pass

        expression_thresholds = read_expression_thresholds(cursor)
        # None found -> install the defaults and read them again.
        if not expression_thresholds and install_default_expression_thresholds(conn):
            expression_thresholds = read_expression_thresholds(conn.cursor())
        if not expression_thresholds:
            print("[WARN] No usable expression thresholds; the Emotion card will show 'Not configured'.")
    finally:
        conn.close()

    if not trained_labels and gesture_cache:
        trained_labels = sorted(gesture_cache.keys())

    return trained_labels, gesture_cache, expression_thresholds


def prepare_live_sequence(raw_buffer, target_frames=SEQUENCE_LENGTH):
    # raw_buffer: per-frame keypoints of the capture window (oldest first)
    """
    Applies the EXACT SAME preprocessing training used (preprocess_sequence, imported from
    P4_extract_features.py) to the live rolling window, so the model sees live input prepared
    identically to the clips it was trained on.
    """
    return preprocess_sequence(np.array(raw_buffer, dtype=np.float32), target_frames=target_frames)


def margin_confidence(value, threshold):
    """0..1 confidence for a metric that crossed its threshold (either direction): the relative distance past it."""
    # e.g. threshold 0.10, value 0.13 -> 30% past it. max(..., 0.01) avoids dividing by ~0.
    margin = abs(value - threshold) / max(abs(threshold), 0.01)
    return float(min(1.0, margin / EXPRESSION_FULL_MARGIN))


def smooth_expression_confidence(active, state, alpha=EXPRESSION_SMOOTHING):
    """
    Blends each active label's confidence with its previous value (kept in `state`, which is updated in place)
    so the Emotion text colour doesn't flicker with landmark jitter. Labels no longer active are forgotten.
    Entries without a confidence (e.g. Neutral) pass through unchanged.
    """
    smoothed, seen = [], set()
    for label, conf in active:
        if conf is not None:
            # Exponential smoothing: new = 30% of this frame + 70% of the previous value.
            previous = state.get(label, conf)
            conf = alpha * conf + (1.0 - alpha) * previous
            state[label] = conf
        seen.add(label)
        smoothed.append((label, conf))
    # Forget labels that are no longer shown.
    for label in [k for k in state if k not in seen]:
        del state[label]
    return smoothed


# ------------------------------------------------------------------------------------------------------------
# Emotions are recognised from COMBINATIONS of facial movements (the idea behind FACS, the Facial Action Coding
# System), not from one measurement each. That matters because one movement can belong to several expressions:
# a real smile also raises the cheeks, which shortens the nose-to-lip distance ("disgust") and narrows the eyes
# ("wincing"). Each emotion below therefore lists the movements it NEEDS, the ones that SUPPORT it, and the ones
# that RULE IT OUT -- e.g. Disgust is ruled out while the mouth corners are smiling.
# ------------------------------------------------------------------------------------------------------------

# Facial movements ("features"). Each is measured against YOUR neutral face; activation 1.0 = the change named by
# that threshold in the expression_thresholds table (P4_setup_db.py). Left/right pairs use the stronger side.
#   name: [(metric, direction, threshold key), ...]   direction +1 = metric grows, -1 = metric shrinks
FACE_FEATURES = {
    'smile':             [('corner_lift_l', +1, 'mouthSmileLeft'), ('corner_lift_r', +1, 'mouthSmileRight')],
    'frown':             [('corner_lift_l', -1, 'mouthFrownLeft'), ('corner_lift_r', -1, 'mouthFrownRight')],
    'brow_raise':        [('inner_brow', +1, 'browInnerUp')],
    'brow_lower':        [('brow_gap', -1, 'browLowerer')],
    'brow_lower_strong': [('brow_gap', -1, 'browSquint')],
    'eye_wide':          [('eye_open_l', +1, 'eyeWideLeft'), ('eye_open_r', +1, 'eyeWideRight')],
    'eye_squint':        [('eye_open_l', -1, 'eyeSquintLeft'), ('eye_open_r', -1, 'eyeSquintRight')],
    'jaw_open':          [('jaw', +1, 'jawOpen')],
    'mouth_narrow':      [('mouth_width', -1, 'mouthPucker')],
    'nose_wrinkle':      [('nose_lip', -1, 'noseSneerLeft'), ('nose_lip', -1, 'noseSneerRight')],
}

# Emotions. label_key: the expression_thresholds row whose display_name is shown (so names stay editable there).
#   needs:    all must be active (activation >= 1)
#   any_of:   at least one must be active (if listed)
#   supports: optional; each active one raises the score and the confidence colour
#   excludes: if any reaches EXCLUDE_ACTIVATION, this emotion is ruled out
EMOTION_RULES = [
    {'label_key': 'mouthSmileLeft', 'default': 'Happy',
     'needs': ['smile'], 'supports': ['eye_squint', 'nose_wrinkle'], 'excludes': ['frown']},
    {'label_key': 'noseSneerLeft', 'default': 'Disgust',
     'needs': ['nose_wrinkle'], 'supports': ['brow_lower', 'frown'], 'excludes': ['smile']},
    {'label_key': 'mouthFrownLeft', 'default': 'Sad / Concerned',
     'needs': ['frown'], 'supports': ['brow_raise'], 'excludes': ['smile']},
    {'label_key': 'browInnerUp', 'default': 'Surprised',
     'needs': ['brow_raise'], 'supports': ['eye_wide', 'jaw_open'], 'excludes': ['brow_lower', 'frown']},
    {'label_key': 'jawOpen', 'default': 'Shocked / Gasping',            # an open mouth alone is just talking
     'needs': ['jaw_open'], 'any_of': ['eye_wide', 'brow_raise'], 'excludes': ['smile']},
    {'label_key': 'eyeWideLeft', 'default': 'Fearful / Startled',
     'needs': ['eye_wide'], 'supports': ['brow_raise'], 'excludes': ['smile', 'jaw_open']},
    {'label_key': 'browSquint', 'default': 'Confused / Question',     # furrowed brows (ASL wh-question)
     'needs': ['brow_lower_strong'], 'excludes': ['smile', 'brow_raise']},
    {'label_key': 'browLowerer', 'default': 'Angry',                  # lowered brows + a tense mouth or eyes
     'needs': ['brow_lower'], 'any_of': ['eye_squint', 'mouth_narrow', 'frown'], 'excludes': ['smile', 'brow_raise']},
    {'label_key': 'eyeSquintLeft', 'default': 'Suspicious / Wincing',
     'needs': ['eye_squint'], 'excludes': ['smile']},
    {'label_key': 'mouthPucker', 'default': 'Skeptical / Doubtful',
     'needs': ['mouth_narrow'], 'excludes': ['smile']},
]
EXCLUDE_ACTIVATION = 0.6   # an excluding movement rules an emotion out from 60% of its threshold (a slight smile)
SUPPORT_BONUS = 0.25       # score added per active supporting movement (so a smile with squinted eyes beats wincing)


def compute_face_metrics(results, image_size=None):
    """
    Geometric measurements of the 468-point face mesh, each a RATIO of the face's own size (S = distance between
    the outer eye corners, landmarks 33 and 263, in pixels), so they don't depend on camera distance or frame shape:

      brow_gap      : mid/inner brow (105,66,107 / 334,296,336) to upper eyelid (159 / 386), both sides averaged
      inner_brow    : inner brow (55 / 285) to nose bridge (6), both sides averaged
      eye_open_l/_r : eyelid opening (159-145 / 386-374)
      corner_lift_* : how far each mouth corner (61 / 291) sits ABOVE the upper-lip centre (13)
      jaw           : inner-lip gap (13-14)
      mouth_width   : mouth corner to corner (61-291)
      nose_lip      : nose bridge (197) to upper lip (0)

    Returns a dict, or None if there is no usable face.
    """
    if not results.face_landmarks:
        return None
    landmarks = results.face_landmarks.landmark
    if len(landmarks) < 468:
        return None
    width, height = image_size if image_size else (1.0, 1.0)
    # MediaPipe gives fractions of the image; multiplying by the pixel size makes x and y comparable.

    def x(i):
        """x position (pixels) of face landmark number i."""
        return landmarks[i].x * width

    def y(i):
        """y position (pixels) of face landmark number i (y grows DOWNWARDS in images)."""
        return landmarks[i].y * height

    # S = distance between the outer eye corners. Every measurement below is divided by it.
    scale = float(np.hypot(x(263) - x(33), y(263) - y(33)))
    if not np.isfinite(scale) or scale < 1e-6:
        return None

    def mean_y(ids):
        """Average y position of several landmarks (used for a whole eyebrow)."""
        return sum(y(i) for i in ids) / len(ids)

    metrics = {
        'brow_gap': (abs(mean_y((105, 66, 107)) - y(159)) + abs(mean_y((334, 296, 336)) - y(386))) / (2 * scale),
        'inner_brow': (abs(y(55) - y(6)) + abs(y(285) - y(6))) / (2 * scale),
        'eye_open_l': abs(y(159) - y(145)) / scale,
        'eye_open_r': abs(y(386) - y(374)) / scale,
        # Positive when the corner is HIGHER than the lip centre (because y grows downwards).
        'corner_lift_l': (y(13) - y(61)) / scale,
        'corner_lift_r': (y(13) - y(291)) / scale,
        'jaw': abs(y(14) - y(13)) / scale,
        'mouth_width': abs(x(291) - x(61)) / scale,
        'nose_lip': abs(y(197) - y(0)) / scale,
    }
    return metrics if all(np.isfinite(v) for v in metrics.values()) else None


def feature_activations(metrics, baseline, thresholds):
    """{feature: activation} -- how far each facial movement is from your neutral face, in units of its threshold."""
    acts = {}
    for name, parts in FACE_FEATURES.items():
        best = None
        # activation = (change from neutral, in the expected direction) / threshold. 1.0 = exactly at
        # the threshold. Missing or zero thresholds are skipped; for left/right pairs the stronger side wins.
        for metric, direction, key in parts:
            threshold = (thresholds.get(key) or {}).get('threshold', 0)
            if threshold and threshold > 0 and metric in metrics and metric in baseline:
                value = direction * (metrics[metric] - baseline[metric]) / threshold
                best = value if best is None else max(best, value)
        if best is not None:
            acts[name] = best
    return acts


def detect_expressions(metrics, baseline, thresholds):
    """
    Scores every emotion in EMOTION_RULES from this frame's facial movements (compared with your neutral face) and
    returns the single best one as [(label, confidence 0..1)], or [] if the face is neutral.
    """
    if not metrics or not baseline or not thresholds:
        return []
    acts = feature_activations(metrics, baseline, thresholds)
    best = None
    # Check each emotion's rule against the movements; keep the highest-scoring one that passes.
    for rule in EMOTION_RULES:
        needs = rule.get('needs', [])
        # Every 'needs' movement must be active (>= 1.0)...
        if not needs or any(acts.get(f, 0.0) < 1.0 for f in needs):
            continue
        any_of = rule.get('any_of', [])
        # ...at least one 'any_of' movement must be active (if the rule has any)...
        if any_of and max(acts.get(f, 0.0) for f in any_of) < 1.0:
            continue
        # ...and no 'excludes' movement may be even partly active (e.g. a slight smile rules out Disgust).
        if any(acts.get(f, 0.0) >= EXCLUDE_ACTIVATION for f in rule.get('excludes', [])):
            continue
        # Score = the weakest needed movement + a bonus for each active supporting movement.
        core = min(acts[f] for f in needs)
        supporting = sum(1 for f in rule.get('supports', []) + any_of if acts.get(f, 0.0) >= 1.0)
        score = core + SUPPORT_BONUS * supporting
        if best is None or score > best[0]:
            label = (thresholds.get(rule['label_key']) or {}).get('display_name') or rule['default']
            # colour: how far past the threshold the main movement is, nudged up by each supporting movement
            confidence = min(1.0, (core - 1.0) / EXPRESSION_FULL_MARGIN + 0.15 * supporting)
            best = (score, label, confidence)
    return [(best[1], best[2])] if best else []


class ExpressionTracker:
    """
    Turns per-frame face metrics into the Emotion card's content: calibrates your neutral face, detects changes
    from it, and holds labels for a few frames so blinks and landmark jitter don't make it flicker.
    """

    def __init__(self, thresholds):
        """Remembers the thresholds and the 'Neutral' label, then starts calibrating."""
        self.thresholds = thresholds
        self.neutral_label = (thresholds.get('faceNeutral') or {}).get('display_name', 'Neutral')
        self.recalibrate()

    def recalibrate(self):
        """Forgets the neutral face and every shown label; the next frames calibrate again."""
        self.samples = []
        self.baseline = None
        self.on_count, self.off_count, self.shown, self.conf_state = {}, {}, {}, {}

    def update(self, metrics):
        """Takes this frame's face measurements and returns what the Emotion card should show: [(label, confidence)]."""
        if metrics is None:
            return [("Face not visible", None)]
        # Still calibrating: collect frames until we have enough, then the median of each measurement
        # becomes the neutral face (the median ignores the odd blink or bad frame).
        if self.baseline is None:
            self.samples.append(metrics)
            if len(self.samples) < EXPRESSION_CALIBRATION_FRAMES:
                return [(CALIBRATING_TEXT, None)]
            self.baseline = {k: float(np.median([m[k] for m in self.samples])) for k in metrics}
            self.samples = []

        # {label: confidence} detected in THIS frame (at most one).
        active = dict(detect_expressions(metrics, self.baseline, self.thresholds))

        # Hysteresis: show a label after EXPRESSION_ON_FRAMES frames in a row, hide it after EXPRESSION_OFF_FRAMES
        for label in set(active) | set(self.on_count) | set(self.shown):
        # Count frames in a row each label is on / off ('|' joins the sets so every label we're tracking is checked).
            if label in active:
                self.on_count[label] = self.on_count.get(label, 0) + 1
                self.off_count[label] = 0
                if self.on_count[label] >= EXPRESSION_ON_FRAMES:
                    self.shown[label] = active[label]
            else:
                self.on_count.pop(label, None)
                self.off_count[label] = self.off_count.get(label, 0) + 1
                if self.off_count[label] >= EXPRESSION_OFF_FRAMES:
                    self.shown.pop(label, None)
                    self.off_count.pop(label, None)

        if not active and not self.shown:
            # Genuinely neutral: let the baseline follow slow posture/lighting changes
            for k, v in metrics.items():
                # move 2% of the way toward the current face each frame
                self.baseline[k] += EXPRESSION_BASELINE_DRIFT * (v - self.baseline[k])

        # Show the most confident label; if nothing is shown, the face is neutral.
        ranked = sorted(self.shown.items(), key=lambda item: -item[1])[:1]   # best guess only
        return smooth_expression_confidence(ranked, self.conf_state) or [(self.neutral_label, None)]


def open_camera(index=0):
    """
    Opens the webcam with the capture backend that works best on each OS (DirectShow, then Media Foundation on
    Windows -- MSMF alone is often slow to start or fails on some laptops; AVFoundation on macOS), falling back
    to OpenCV's default. Returns an opened cv2.VideoCapture, or None.
    """
    if sys.platform.startswith('win'):
        backends = [getattr(cv2, 'CAP_DSHOW', None), getattr(cv2, 'CAP_MSMF', None), None]
    elif sys.platform == 'darwin':
        backends = [getattr(cv2, 'CAP_AVFOUNDATION', None), None]
    else:
        backends = [None]

    # Try each backend in turn until one opens the camera AND actually delivers a frame.
    for backend in backends:
        try:
            cap = cv2.VideoCapture(index) if backend is None else cv2.VideoCapture(index, backend)
        except Exception:
            continue
        if cap is not None and cap.isOpened():
            if CAMERA_SIZE:                   # a request: cameras that can't do it keep their own size
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
            ok, frame = cap.read()            # some backends "open" but never deliver frames
            if ok and frame is not None and frame.size:
                return cap
        try:
            cap.release()
        except Exception:
            pass
    return None


def run_recognition_engine(model, trained_labels, gesture_cache, expression_thresholds, sequence_length):
    """
    The live loop: camera frame -> MediaPipe -> sign prediction + emotion -> draw -> handle keys.
    Runs until the user returns to the menu or closes the window.
    """
    window_name = 'SAIgn - Live Recognition Engine'
    labels = trained_labels if trained_labels else ['UNKNOWN']

    if not hasattr(mp, 'solutions'):
        raise ImportError(
            "This MediaPipe version has no legacy 'mp.solutions' API. "
            "Fix: pip install mediapipe==0.10.14"
        )
    mp_holistic = mp.solutions.holistic

    cap = open_camera(CAMERA_INDEX)
    if cap is None:
        if sys.platform == 'darwin':
            hint = ("On macOS, allow camera access for the app you run Python from (Terminal, VS Code, PyCharm...) "
                    "in System Settings > Privacy & Security > Camera, then restart that app.")
        elif sys.platform.startswith('win'):
            hint = ("On Windows, check Settings > Privacy & security > Camera: 'Camera access' and 'Let desktop apps "
                    "access your camera' must be on.")
        else:
            hint = "Check that the camera is connected and you have permission to use it."
        raise RuntimeError(f"Could not open the webcam (camera index {CAMERA_INDEX}). Make sure no other app is "
                           f"using it. {hint}")

    # Everything the loop needs to remember between frames:
    raw_buffer = deque(maxlen=600)   # (timestamp, keypoints); pruned to the last CAPTURE_WINDOW_SEC every frame
    # the latest predictions, for the vote
    prediction_history = deque(maxlen=DEBOUNCE_WINDOW_SIZE)
    frame_index = 0
    fps, last_frame_time = None, None

    # the confirmed sign shown on screen, and its confidence
    current_gesture = WAITING_TEXT
    display_confidence = 0.0
    no_hand_frames = 0
    consecutive_errors = 0
    expression_tracker = ExpressionTracker(expression_thresholds) if expression_thresholds else None

    try:
        ui = LiveScreen(window_name)
        # Create MediaPipe once; 'with' closes it automatically when the loop ends.
        with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret or frame is None:
                    raise RuntimeError(
                        "The camera stopped delivering frames. Check the connection and that no other "
                        "app is using it, then press Start again."
                    )
                if frame.size == 0:
                    continue

                # OpenCV gives BGR colours, MediaPipe wants RGB. Marking the image read-only lets MediaPipe
                # skip making a copy (a little faster).
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                try:
                    results = holistic.process(image)
                    consecutive_errors = 0
                except Exception as e:
                    consecutive_errors += 1
                    print(f"[WARN] MediaPipe processing error ({consecutive_errors}/5): {e}")
                    # One bad frame is skipped; five in a row means something is really wrong.
                    if consecutive_errors >= 5:
                        raise RuntimeError(
                            "MediaPipe failed repeatedly while processing camera frames (details in the console). "
                            "Press Start to try again."
                        )
                    try:
                        holistic.reset()
                    except Exception:
                        pass
                    continue

                # Count how many frames in a row have had no hands (used to reset the vote and the shown sign).
                hands_visible = bool(results.left_hand_landmarks or results.right_hand_landmarks)
                if hands_visible:
                    no_hand_frames = 0
                else:
                    no_hand_frames += 1

                # Frames per second: 1 / time since the last frame, smoothed (90% old + 10% new) so the number is readable.
                now = time.perf_counter()
                if last_frame_time is not None and now > last_frame_time:
                    instant = 1.0 / (now - last_frame_time)
                    fps = instant if fps is None else 0.9 * fps + 0.1 * instant   # smoothed for display
                last_frame_time = now
                frame_index += 1

                # Add this frame's 154 numbers (with its time) to the window, then drop frames older than CAPTURE_WINDOW_SEC.
                keypoints = extract_frame_landmarks(results, image_size=(frame.shape[1], frame.shape[0]))
                raw_buffer.append((now, keypoints))
                while raw_buffer and now - raw_buffer[0][0] > CAPTURE_WINDOW_SEC:
                    raw_buffer.popleft()

                if no_hand_frames >= VOTE_CLEAR_NO_HAND_FRAMES:
                    prediction_history.clear()

                # Hands gone for a while -> back to 'waiting'. Otherwise, if hands are visible, the window has
                # enough frames and this is a prediction frame, ask the model.
                if no_hand_frames >= NO_HAND_RESET_FRAMES:
                    current_gesture = WAITING_TEXT
                    display_confidence = 0.0
                elif (hands_visible and len(raw_buffer) >= MIN_WINDOW_FRAMES
                      and frame_index % PREDICT_EVERY_N_FRAMES == 0):
                    aligned_seq = prepare_live_sequence([kp for _, kp in raw_buffer], target_frames=sequence_length)
                    # The model expects a batch: (1 clip, 30 frames, 154 values). It returns one probability per sign.
                    input_tensor = np.expand_dims(aligned_seq, axis=0)
                    res = np.asarray(model(input_tensor, training=False))[0]
                    prediction_idx = int(np.argmax(res))
                    frame_confidence = float(res[prediction_idx])

                    raw_label = labels[prediction_idx] if prediction_idx < len(labels) else "UNKNOWN"

                    cached_data = gesture_cache.get(raw_label, {
                        'display_name': raw_label.replace('_', ' ').title(),
                        'min_score': 0.40
                    })

                    # Below the sign's minimum confidence -> vote for 'uncertain' instead.
                    if frame_confidence >= cached_data['min_score']:
                        frame_candidate = cached_data['display_name']
                    else:
                        frame_candidate = UNCERTAIN_TEXT

                    prediction_history.append((frame_candidate, frame_confidence))

                    # Debounce: only change the shown sign when at least DEBOUNCE_CONSENSUS_COUNT of the last
                    # DEBOUNCE_WINDOW_SIZE predictions agree. Its confidence = the average of those agreeing predictions.
                    vote_counts = Counter(cand for cand, _ in prediction_history)
                    most_common_gesture, vote_count = vote_counts.most_common(1)[0]

                    if vote_count >= DEBOUNCE_CONSENSUS_COUNT:
                        current_gesture = most_common_gesture
                        matching_scores = [
                            score for cand, score in prediction_history
                            if cand == most_common_gesture
                        ]
                        display_confidence = float(np.mean(matching_scores)) if matching_scores else frame_confidence

                # Emotion card content: list of (label, confidence) pairs; confidence None = shown in white.
                if expression_tracker is None:
                    expression = [("Not configured", None)]
                else:
                    expression = expression_tracker.update(
                        compute_face_metrics(results, image_size=(frame.shape[1], frame.shape[0])))

                shown_confidence = None if current_gesture == WAITING_TEXT else display_confidence
                cv2.imshow(window_name, ui.render(frame, results, current_gesture, shown_confidence, expression,
                                                 hands_visible=hands_visible, fps=fps))

                # Wait 1 ms for a key press (this also lets OpenCV refresh the window). '& 0xFF' keeps just the key code.
                key = cv2.waitKey(1) & 0xFF
                back_to_menu = ui.handle_key(key)
                if ui.take_recalibrate_request() and expression_tracker is not None:
                    expression_tracker.recalibrate()   # 'Recalibrate' button or R: measure your neutral face again
                if back_to_menu or is_window_closed(window_name):
                    break
    finally:
        # Always free the camera and close the window, even after an error.
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)


# ==============================================================================
# MAIN PROGRAM EXECUTION ENTRY POINT
# ==============================================================================
def main():
    """Loads the model, checks it matches the current feature format, then alternates between the menu and the live engine."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. "
            "Please run your training script to generate the trained model."
        )

    model = load_model(MODEL_PATH, compile=False)  # inference only; avoids optimizer/loss deserialization issues

    # Read the input/output sizes from the model itself: (batch, frames, values per frame) and (batch, number of signs).
    input_shape = model.input_shape[0] if isinstance(model.input_shape, list) else model.input_shape
    output_shape = model.output_shape[0] if isinstance(model.output_shape, list) else model.output_shape

    seq_len = input_shape[1] or SEQUENCE_LENGTH
    feature_dim = input_shape[2]
    if feature_dim != EXPECTED_FEATURE_DIM:
        print(
            f"[ERROR] '{os.path.basename(MODEL_PATH)}' expects {feature_dim} values per frame, but the current "
            f"feature format (v{FEATURE_VERSION}) produces {EXPECTED_FEATURE_DIM}. The model was trained on an older "
            "feature format: run P4_train_model.py to re-extract features and retrain, then start this again."
        )
        sys.exit(1)

    model_num_classes = output_shape[-1]

    menu_message = None
    # Menu loop: reload the database each time (so edits apply without restarting), show the menu, act on the choice.
    while True:
        trained_labels, gesture_cache, expression_thresholds = load_db_cache()
        if trained_labels and len(trained_labels) != model_num_classes:
            print(
                f"[WARN] Loaded {len(trained_labels)} class label(s), "
                f"but model outputs {model_num_classes} class(es). Retrain the model if labels changed."
            )

        system_info = {
            'signs': len(trained_labels) or model_num_classes,
            'expressions': bool(expression_thresholds),
            'mismatch': bool(trained_labels) and len(trained_labels) != model_num_classes,
        }
        action = show_main_menu(menu_message, system_info)
        menu_message = None

        if action == 'QUIT':
            print("Exiting SAIgn Engine cleanly. Goodbye!")
            break
        elif action == 'START':
            try:
                run_recognition_engine(model, trained_labels, gesture_cache, expression_thresholds, seq_len)
            except (RuntimeError, ImportError) as e:
                # e.g. webcam unavailable / MediaPipe without mp.solutions: report on the menu instead of crashing
                print(f"[ERROR] {e}")
                menu_message = str(e)


if __name__ == "__main__":
    main()