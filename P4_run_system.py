import json
import operator
import os
import sqlite3
import sys
from collections import deque, Counter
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

SEQUENCE_LENGTH = TARGET_FRAMES          # kept in sync with P4_extract_features.py by import, not by copy
EXPECTED_FEATURE_DIM = FEATURE_DIM       # ditto
RAW_CAPTURE_WINDOW = 45  # ~1.5s rolling capture buffer before preprocessing (gap fill, trim, resample)
EXPRESSION_SEED_VERSION = 2  # Must match P4_setup_db.py. v2 = face-size-normalised ratio thresholds.

CAMERA_INDEX = 0          # 0 = built-in/default webcam; try 1, 2... for an external camera

DEBOUNCE_WINDOW_SIZE = 8
DEBOUNCE_CONSENSUS_COUNT = 5
VOTE_CLEAR_NO_HAND_FRAMES = 5   # Flush stale vote history after ~0.17s without hands
NO_HAND_RESET_FRAMES = 15       # Reset active sign HUD after ~0.5s with no hands visible

# Emotion "confidence" (drives the Emotion text colour). Expressions come from geometric thresholds, not a model,
# so confidence is derived from how far the measurement is past its threshold, relative to the threshold:
# just past it -> 0% (red), EXPRESSION_FULL_MARGIN beyond it -> 100% (green).
EXPRESSION_FULL_MARGIN = 0.5
EXPRESSION_SMOOTHING = 0.3      # per-frame blend toward the new value (0..1); lower = steadier colours

# ==============================================================================
# HELPER FUNCTIONS: DATABASE, LABELS & SIGNAL PROCESSING
# ==============================================================================
def load_trained_classes():
    """
    Loads the frozen class index array saved during training (classes.json),
    falling back to alphabetical unique labels from SQLite if classes.json is missing.
    """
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


def load_db_cache():
    """
    Loads display name mappings, confidence thresholds, and facial expression
    thresholds from SQLite.
    """
    trained_labels = load_trained_classes()
    gesture_cache = {}
    expression_thresholds = {}

    if not os.path.exists(DB_PATH):
        return trained_labels, gesture_cache, expression_thresholds

    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    try:
        cursor = conn.cursor()

        try:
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

        try:
            cursor.execute("SELECT blendshape_name, display_name, activation_threshold FROM expression_thresholds;")
            for blendshape, display_name, threshold in cursor.fetchall():
                if not blendshape or threshold is None:
                    continue
                try:
                    parsed_threshold = float(threshold)
                except (TypeError, ValueError):
                    continue
                expression_thresholds[blendshape] = {
                    'display_name': display_name or blendshape,
                    'threshold': parsed_threshold
                }
        except sqlite3.OperationalError:
            pass

        # Thresholds seeded by older P4_setup_db.py versions use raw image-fraction units that
        # are incompatible with the ratio-based metrics below, so don't apply them.
        try:
            row = cursor.execute("SELECT value FROM app_meta WHERE key = 'expression_seed_version';").fetchone()
            seed_version = int(row[0]) if row and str(row[0]).strip().isdigit() else 0
        except sqlite3.OperationalError:
            seed_version = 0
        if expression_thresholds and seed_version < EXPRESSION_SEED_VERSION:
            print("[WARN] expression_thresholds in the database use the old unit system. "
                  "Re-run P4_setup_db.py to install the updated values; expression detection is disabled until then.")
            expression_thresholds = {}
    finally:
        conn.close()

    if not trained_labels and gesture_cache:
        trained_labels = sorted(gesture_cache.keys())

    return trained_labels, gesture_cache, expression_thresholds


def prepare_live_sequence(raw_buffer, target_frames=SEQUENCE_LENGTH):
    """
    Applies the EXACT SAME preprocessing training used (preprocess_sequence, imported from
    P4_extract_features.py) to the live rolling window, so the model sees live input prepared
    identically to the clips it was trained on.
    """
    return preprocess_sequence(np.array(raw_buffer, dtype=np.float32), target_frames=target_frames)


def margin_confidence(value, threshold):
    """0..1 confidence for a metric that crossed its threshold (either direction): the relative distance past it."""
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
            previous = state.get(label, conf)
            conf = alpha * conf + (1.0 - alpha) * previous
            state[label] = conf
        seen.add(label)
        smoothed.append((label, conf))
    for label in [k for k in state if k not in seen]:
        del state[label]
    return smoothed


def detect_expressions(results, thresholds, image_size=None):
    """
    Geometric facial-expression detection from the 468-point face mesh.

    Every metric is expressed as a RATIO of the face's own size (S = distance between the outer
    eye corners, landmarks 33 and 263), measured in PIXELS (image_size = (width, height)). That makes
    thresholds independent of camera distance and frame aspect ratio. Metric definitions
    (thresholds in the DB's expression_thresholds table are in these units):

      browSquint / browLowerer : |lm70.y  - lm159.y| / S     brow-to-eyelid gap          (smaller = lowered)
      browInnerUp              : |lm55.y  - lm6.y|   / S     inner brow-to-nose bridge   (larger  = raised)
      eyeWide* / eyeSquint*    : |lid_top.y - lid_bottom.y| / S  (159/145 and 386/374)   (larger = wider)
      mouthSmile*              : (lm13.y - corner.y) / S     corner LIFT above upper-lip centre (corners 61 / 291)
      mouthFrown*              : (corner.y - lm13.y) / S     corner DROP below upper-lip centre
      jawOpen                  : |lm14.y - lm13.y|   / S     inner-lip gap
      mouthPucker              : |lm291.x - lm61.x|  / S     mouth width                 (smaller = puckered)
      noseSneer*               : |lm197.y - lm0.y|   / S     nose bridge-to-upper-lip    (smaller = sneer)

    Returns a list of (label, confidence) pairs, where confidence (0..1) is how far the metric is past its
    threshold (see margin_confidence). The "Neutral" fallback has confidence None.
    """
    active_emotions = []
    if not results.face_landmarks or not thresholds:
        return active_emotions

    landmarks = results.face_landmarks.landmark
    if len(landmarks) < 468:
        return active_emotions

    width, height = image_size if image_size else (1.0, 1.0)

    def px(i):
        return landmarks[i].x * width, landmarks[i].y * height

    (lx, ly), (rx, ry) = px(33), px(263)
    scale = float(np.hypot(rx - lx, ry - ly))
    if not np.isfinite(scale) or scale < 1e-6:
        return active_emotions

    def vdist(a, b):
        return abs(px(a)[1] - px(b)[1]) / scale

    def vdiff(a, b):  # signed: (a.y - b.y) / S   (image y grows downward)
        return (px(a)[1] - px(b)[1]) / scale

    def hdist(a, b):
        return abs(px(a)[0] - px(b)[0]) / scale

    def add(label, conf):
        for i, (existing, existing_conf) in enumerate(active_emotions):
            if existing == label:  # same label from two metrics: keep the stronger evidence
                if conf is not None and (existing_conf is None or conf > existing_conf):
                    active_emotions[i] = (label, conf)
                return
        active_emotions.append((label, conf))

    def pair_check(left_key, right_key, left_val, right_val, op, default_label):
        hits = [
            margin_confidence(val, thresholds[key]['threshold'])
            for key, val in ((left_key, left_val), (right_key, right_val))
            if key in thresholds and op(val, thresholds[key]['threshold'])
        ]
        if hits:
            source = thresholds.get(left_key) or thresholds.get(right_key) or {}
            add(source.get('display_name', default_label), max(hits))

    # Brow furrow / squint (stricter 'browSquint' checked before 'browLowerer')
    if 'browLowerer' in thresholds or 'browSquint' in thresholds:
        brow_gap = vdist(70, 159)
        if 'browSquint' in thresholds and brow_gap < thresholds['browSquint']['threshold']:
            add(thresholds['browSquint']['display_name'], margin_confidence(brow_gap, thresholds['browSquint']['threshold']))
        elif 'browLowerer' in thresholds and brow_gap < thresholds['browLowerer']['threshold']:
            add(thresholds['browLowerer']['display_name'], margin_confidence(brow_gap, thresholds['browLowerer']['threshold']))

    # Inner brow raise
    if 'browInnerUp' in thresholds and vdist(55, 6) > thresholds['browInnerUp']['threshold']:
        add(thresholds['browInnerUp']['display_name'], margin_confidence(vdist(55, 6), thresholds['browInnerUp']['threshold']))

    # Eye aperture (shared between eyeWide and eyeSquint)
    left_eye_open = vdist(159, 145)
    right_eye_open = vdist(386, 374)
    pair_check('eyeWideLeft', 'eyeWideRight', left_eye_open, right_eye_open, operator.gt, 'Fearful / Startled')
    pair_check('eyeSquintLeft', 'eyeSquintRight', left_eye_open, right_eye_open, operator.lt, 'Suspicious / Wincing')

    # Smile (corners lifted above the upper-lip centre) / Frown (corners dropped below it)
    if 'mouthSmileLeft' in thresholds or 'mouthSmileRight' in thresholds:
        pair_check('mouthSmileLeft', 'mouthSmileRight',
                   vdiff(13, 61), vdiff(13, 291), operator.gt, 'Happy')

    if 'mouthFrownLeft' in thresholds or 'mouthFrownRight' in thresholds:
        pair_check('mouthFrownLeft', 'mouthFrownRight',
                   vdiff(61, 13), vdiff(291, 13), operator.gt, 'Sad / Concerned')

    # Jaw drop / open mouth
    if 'jawOpen' in thresholds and vdist(14, 13) > thresholds['jawOpen']['threshold']:
        add(thresholds['jawOpen']['display_name'], margin_confidence(vdist(14, 13), thresholds['jawOpen']['threshold']))

    # Mouth pucker / horizontal narrowing
    if 'mouthPucker' in thresholds and hdist(291, 61) < thresholds['mouthPucker']['threshold']:
        add(thresholds['mouthPucker']['display_name'], margin_confidence(hdist(291, 61), thresholds['mouthPucker']['threshold']))

    # Nose sneer
    if 'noseSneerLeft' in thresholds or 'noseSneerRight' in thresholds:
        nose_dist = vdist(197, 0)
        pair_check('noseSneerLeft', 'noseSneerRight', nose_dist, nose_dist, operator.lt, 'Disgust')

    # Neutral fallback
    if not active_emotions and 'faceNeutral' in thresholds:
        add(thresholds['faceNeutral']['display_name'], None)

    return active_emotions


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

    for backend in backends:
        try:
            cap = cv2.VideoCapture(index) if backend is None else cv2.VideoCapture(index, backend)
        except Exception:
            continue
        if cap is not None and cap.isOpened():
            ok, frame = cap.read()            # some backends "open" but never deliver frames
            if ok and frame is not None and frame.size:
                return cap
        try:
            cap.release()
        except Exception:
            pass
    return None


def run_recognition_engine(model, trained_labels, gesture_cache, expression_thresholds, sequence_length):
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

    raw_buffer = deque(maxlen=max(RAW_CAPTURE_WINDOW, sequence_length))
    prediction_history = deque(maxlen=DEBOUNCE_WINDOW_SIZE)

    current_gesture = WAITING_TEXT
    display_confidence = 0.0
    no_hand_frames = 0
    consecutive_errors = 0
    expression_state = {}   # smoothed per-label emotion confidence (see smooth_expression_confidence)

    try:
        ui = LiveScreen(window_name)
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

                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                try:
                    results = holistic.process(image)
                    consecutive_errors = 0
                except Exception as e:
                    consecutive_errors += 1
                    print(f"[WARN] MediaPipe processing error ({consecutive_errors}/5): {e}")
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

                hands_visible = bool(results.left_hand_landmarks or results.right_hand_landmarks)
                if hands_visible:
                    no_hand_frames = 0
                else:
                    no_hand_frames += 1

                keypoints = extract_frame_landmarks(results, image_size=(frame.shape[1], frame.shape[0]))
                raw_buffer.append(keypoints)

                if no_hand_frames >= VOTE_CLEAR_NO_HAND_FRAMES:
                    prediction_history.clear()

                if no_hand_frames >= NO_HAND_RESET_FRAMES:
                    current_gesture = WAITING_TEXT
                    display_confidence = 0.0
                elif len(raw_buffer) >= sequence_length and hands_visible:
                    aligned_seq = prepare_live_sequence(raw_buffer, target_frames=sequence_length)
                    input_tensor = np.expand_dims(aligned_seq, axis=0)
                    res = np.asarray(model(input_tensor, training=False))[0]
                    prediction_idx = int(np.argmax(res))
                    frame_confidence = float(res[prediction_idx])

                    raw_label = labels[prediction_idx] if prediction_idx < len(labels) else "UNKNOWN"

                    cached_data = gesture_cache.get(raw_label, {
                        'display_name': raw_label.replace('_', ' ').title(),
                        'min_score': 0.40
                    })

                    if frame_confidence >= cached_data['min_score']:
                        frame_candidate = cached_data['display_name']
                    else:
                        frame_candidate = UNCERTAIN_TEXT

                    prediction_history.append((frame_candidate, frame_confidence))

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
                if not results.face_landmarks:
                    expression_state.clear()
                    expression = [("Face not visible", None)]
                elif not expression_thresholds:
                    expression_state.clear()
                    expression = [("Not configured", None)]
                else:
                    active_expressions = detect_expressions(
                        results, expression_thresholds,
                        image_size=(frame.shape[1], frame.shape[0])
                    )
                    # strongest evidence first (None, i.e. Neutral, sorts last), then show at most two labels
                    active_expressions.sort(key=lambda item: 2.0 if item[1] is None else -item[1])
                    expression = smooth_expression_confidence(active_expressions[:2], expression_state) \
                        or [("Neutral", None)]

                shown_confidence = None if current_gesture == WAITING_TEXT else display_confidence
                cv2.imshow(window_name, ui.render(frame, results, current_gesture, shown_confidence, expression,
                                                 hands_visible=hands_visible))

                key = cv2.waitKey(10) & 0xFF
                if ui.handle_key(key) or is_window_closed(window_name):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)


# ==============================================================================
# MAIN PROGRAM EXECUTION ENTRY POINT
# ==============================================================================
def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. "
            "Please run your training script to generate the trained model."
        )

    model = load_model(MODEL_PATH, compile=False)  # inference only; avoids optimizer/loss deserialization issues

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