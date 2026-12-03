"""
P4_extract_features.py -- turns every training video into a small block of numbers the model can learn from.

A neural network can't watch a video directly. For each video in media_dataset/<sign>/ this script:
  1. runs MediaPipe Holistic on every frame to find the body and both hands (x/y/z points),
  2. converts those points into FEATURE_DIM (154) numbers per frame that don't depend on where the signer
     stands or how far they are from the camera (see FEATURE LAYOUT below),
  3. cleans up the sequence (fills short hand dropouts, trims hand-free frames at the start/end) and
     stretches/squeezes it to exactly TARGET_FRAMES (30) frames,
  4. saves the result as extracted_features/<sign>_<video>_features_v2.npy and records it in saign_vision.db.

Videos that already have a valid .npy file are skipped, so re-running only processes new videos.
The same per-frame conversion and preprocessing functions are imported by P4_run_system.py (live webcam) and
P4_train_model.py (augmentation), so training and live recognition always prepare data identically.

Run:  python P4_extract_features.py      (after downloading videos with P4_get_msasl.py / P4_get_wlasl.py)
"""
import json
import os
import sqlite3
import tempfile
# tempfile: safe temporary files; cv2 (OpenCV): reads video frames; mediapipe: finds body/hand points;
# numpy: fast number arrays; scipy's interp1d: stretches a sequence to a new length.
import cv2
import mediapipe as mp
import numpy as np
from scipy.interpolate import interp1d

# --- System & Path Configurations ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(SCRIPT_DIR, 'saign_vision.db')
DATASET_DIR = os.path.join(SCRIPT_DIR, 'media_dataset')
FEATURES_DIR = os.path.join(SCRIPT_DIR, 'extracted_features')
BOX_INDEX_PATH = os.path.join(DATASET_DIR, '.msasl_boxes.json')  # signer bounding boxes, written by P4_get_msasl.py

# Every clip is resampled to this many frames, because the model needs a fixed-size input.
TARGET_FRAMES = 30
VALID_VIDEO_EXTS = ('.mp4', '.avi', '.mov', '.mkv')

# ==============================================================================
# FEATURE LAYOUT (version 2)
# ==============================================================================
# Bump FEATURE_VERSION whenever the per-frame layout or the sequence preprocessing changes. It is part of
# every cached .npy file name, so features made by an older version are never reused by mistake.
#
# v1 stored raw image coordinates (0..1 across the frame) for all 33 pose points + both hands = 225 values.
# The same sign then looked different depending on where the signer stood and how far from the camera they
# were, which is the main reason validation accuracy was low. v2 is position-, size- and aspect-independent:
#
#   body  (22) : 11 upper-body pose points, x/y, relative to the shoulder midpoint, divided by shoulder width
#                (nose, eyes, mouth corners, shoulders, elbows, wrists; legs/hips are usually off-screen noise)
#   each hand (66, left then right):
#       [0]     presence flag (1 = detected or gap-filled, 0 = missing -> the rest of the block is 0)
#       [1:3]   wrist position in the body frame (same units as the body points)  -> WHERE the hand is
#       [3:66]  21 points x/y/z relative to the wrist, divided by hand size        -> the HANDSHAPE
FEATURE_VERSION = 2
# MediaPipe pose point numbers: 0 nose, 2/5 eyes, 9/10 mouth corners, 11/12 shoulders, 13/14 elbows, 15/16 wrists.
BODY_POINTS = (0, 2, 5, 9, 10, 11, 12, 13, 14, 15, 16)
BODY_MIRROR_PAIRS = ((2, 5), (9, 10), (11, 12), (13, 14), (15, 16))   # pose ids swapped by a left/right mirror
BODY_DIM = len(BODY_POINTS) * 2                                        # 22
HAND_DIM = 1 + 2 + 21 * 3                                              # 66
# Where each block starts inside the 154-number frame vector: [body 0-21][left hand 22-87][right hand 88-153].
LEFT_HAND_OFFSET = BODY_DIM                                            # 22
RIGHT_HAND_OFFSET = BODY_DIM + HAND_DIM                                # 88
HAND_OFFSETS = (LEFT_HAND_OFFSET, RIGHT_HAND_OFFSET)
FEATURE_DIM = BODY_DIM + 2 * HAND_DIM                                  # 154
FEATURE_CLIP = 10.0          # caps values if a shoulder/hand size is badly under-estimated for one frame

# --- Sequence preprocessing ---
MAX_GAP_FILL_FRAMES = 6      # hand/body dropouts up to this long are interpolated instead of left as zeros
MIN_ACTIVE_FRAMES = 10       # never trim a sequence below this many frames
EDGE_PAD_FRAMES = 2          # frames kept either side of the hands-visible span when trimming
BOX_MARGIN = 0.10            # extra space added around an MS-ASL signer box before cropping (fraction of box size)
MIN_CROP_PX = 96             # boxes smaller than this (after margin) are ignored


class HolisticSession:
    """Manages MediaPipe Holistic lifecycle with automatic recovery if a video corrupts the graph."""

    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        """Stores MediaPipe's confidence settings (how sure it must be to report a body/hand). No tracker is created yet."""
        # Nothing MediaPipe-related is touched here: the graph is created lazily, only when a video
        # actually needs extraction. Callers that only use already-extracted features (e.g. the training
        # script) then work even if this MediaPipe build has no legacy 'mp.solutions' API.
        self._det_conf = min_detection_confidence
        self._trk_conf = min_tracking_confidence
        self._extractor = None

    def _create(self):
        """Builds a fresh MediaPipe Holistic tracker (or explains how to fix an incompatible MediaPipe install)."""
        if not hasattr(mp, 'solutions'):
            raise ImportError(
                "This MediaPipe build does not expose the legacy 'mp.solutions' API, so new videos cannot "
                "be processed. Install a version that does, e.g.: pip install mediapipe==0.10.14"
            )
        return mp.solutions.holistic.Holistic(
            # False = treat frames as a video: track points from frame to frame (faster, steadier).
            static_image_mode=False,
            min_detection_confidence=self._det_conf,
            min_tracking_confidence=self._trk_conf
        )

    def __enter__(self):
        """Lets this class be used with 'with HolisticSession() as s:' so it is always closed afterwards."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Runs automatically at the end of the 'with' block (even after an error) and frees MediaPipe."""
        self.close()

    def close(self):
        """Shuts the MediaPipe tracker down and releases its memory. Safe to call more than once."""
        if self._extractor is not None:
            try:
                self._extractor.close()
            except Exception:
                pass
            self._extractor = None

    def reset_or_recreate(self):
        """Called before each new video: forgets the previous video's tracking (or rebuilds the tracker if that fails)."""
        if self._extractor is None:
            self._extractor = self._create()
            return
        try:
            self._extractor.reset()
        except Exception:
            self.close()
            self._extractor = self._create()

    def process(self, rgb_frame):
        """Runs MediaPipe on one RGB image and returns its results (body, hand and face points)."""
        if self._extractor is None:
            self._extractor = self._create()
        try:
            return self._extractor.process(rgb_frame)
        except Exception:
            # Close poisoned C++ graph before re-raising so subsequent videos stay clean
            self.close()
            raise


def extract_frame_landmarks(results, image_size=None):
    """
    Turns ONE MediaPipe Holistic result into a float32 vector of FEATURE_DIM values (layout above).

    image_size = (width, height) of the image MediaPipe saw. MediaPipe's x and y are fractions of the width
    and height respectively, so without it a 16:9 video and a 4:3 webcam would give differently squashed
    shapes. Single source of truth for the per-frame layout: training-time extraction AND live inference
    (P4_run_system.py) both call this.
    """
    # MediaPipe gives x as a fraction of the WIDTH and y as a fraction of the HEIGHT. Multiplying x by
    # width/height puts both in the same units, so a circle stays a circle on any camera shape.
    aspect = (float(image_size[0]) / float(image_size[1])) if image_size and image_size[1] else 1.0
    # Start with all zeros: anything that isn't detected simply stays 0.
    out = np.zeros(FEATURE_DIM, dtype=np.float32)

    center, scale = None, None
    pose = getattr(results, 'pose_landmarks', None)
    if pose is not None and len(pose.landmark) >= 33:
        lm = pose.landmark
        # Points 11/12 are the shoulders. Their midpoint becomes the origin (0, 0) and their distance the unit
        # of length, so the numbers are the same whether the signer is near, far, left or right in the picture.
        ls = np.array([lm[11].x * aspect, lm[11].y])
        rs = np.array([lm[12].x * aspect, lm[12].y])
        width = float(np.linalg.norm(ls - rs))
        # Skip the body if the shoulder width is invalid or ~0 (dividing by it would explode).
        if np.isfinite(width) and width > 1e-4:
            center, scale = (ls + rs) / 2.0, width
            pts = np.array([[lm[i].x * aspect, lm[i].y] for i in BODY_POINTS], dtype=np.float64)
            # (point - centre) / shoulder width, then .ravel() flattens the 11 (x, y) pairs into 22 numbers.
            out[:BODY_DIM] = ((pts - center) / scale).ravel()

    # Same idea for each hand. Each hand gets: a 'present' flag, WHERE the wrist is (relative to the body)
    # and the HANDSHAPE (the 21 finger points relative to the wrist, divided by the hand's size).
    for hand, offset in ((getattr(results, 'left_hand_landmarks', None), LEFT_HAND_OFFSET),
                         (getattr(results, 'right_hand_landmarks', None), RIGHT_HAND_OFFSET)):
        if hand is None or len(hand.landmark) != 21:
            # Hand not detected: leave its whole block at 0 (the presence flag 0 says 'missing').
            continue
        pts = np.array([[p.x * aspect, p.y, p.z * aspect] for p in hand.landmark], dtype=np.float64)
        wrist = pts[0]
        size = float(np.linalg.norm(pts[9, :2] - wrist[:2]))      # wrist -> middle-finger knuckle
        if not np.isfinite(size) or size < 1e-4:
            continue
        # presence flag
        out[offset] = 1.0
        # Wrist position is only meaningful if the body (our reference frame) was found.
        if center is not None:
            out[offset + 1:offset + 3] = (wrist[:2] - center) / scale
        out[offset + 3:offset + HAND_DIM] = ((pts - wrist) / size).ravel()

    # Final safety net: replace any invalid numbers with 0 and cap extreme values at +/-FEATURE_CLIP.
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(out, -FEATURE_CLIP, FEATURE_CLIP).astype(np.float32)


def _crop_rect(box, frame_w, frame_h):
    """Pixel crop (x1, y1, x2, y2) for a normalised MS-ASL box [ymin, xmin, ymax, xmax], or None."""
    if not box or len(box) != 4:
        return None
    try:
        ymin, xmin, ymax, xmax = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    if not (0.0 <= xmin < xmax <= 1.0 and 0.0 <= ymin < ymax <= 1.0):
        return None
    # Widen the box by 10% on each side so hands near the edge aren't cut off, then convert fractions to pixels.
    mx, my = (xmax - xmin) * BOX_MARGIN, (ymax - ymin) * BOX_MARGIN
    x1, x2 = int(max(0.0, xmin - mx) * frame_w), int(min(1.0, xmax + mx) * frame_w)
    y1, y2 = int(max(0.0, ymin - my) * frame_h), int(min(1.0, ymax + my) * frame_h)
    # Too small to be trusted (probably a bad box) -> don't crop.
    if x2 - x1 < MIN_CROP_PX or y2 - y1 < MIN_CROP_PX:
        return None
    if x2 - x1 >= frame_w * 0.98 and y2 - y1 >= frame_h * 0.98:
        return None  # box covers the whole frame: cropping would change nothing
    return x1, y1, x2, y2


def extract_video_landmarks(video_path, holistic_session, box=None):
    """
    Reads a video frame-by-frame, runs MediaPipe Holistic and returns per-frame features, shape (frames, FEATURE_DIM).
    box: optional MS-ASL signer box [ymin, xmin, ymax, xmax] (normalised). The frame is cropped to it first, so
    MediaPipe tracks the signer (not someone else in the shot) and small hands get more pixels.
    """
    # Open the video file for reading, frame by frame.
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[WARN] Could not open video file: {video_path}. Skipping...")
        return np.empty((0, FEATURE_DIM), dtype=np.float32)

    video_features = []
    crop = None
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            # ret is False when the video has no more frames.
            if not ret or frame is None:
                break
            if frame.size == 0:
                continue
            # Work out the crop rectangle once (from the first frame's size). 'or False' remembers
            # 'box was unusable' so we don't recalculate it for every frame.
            if box is not None and crop is None:
                crop = _crop_rect(box, frame.shape[1], frame.shape[0]) or False
            if crop:
                x1, y1, x2, y2 = crop
                # Keep only the pixels inside the box (rows y1..y2, columns x1..x2).
                frame = frame[y1:y2, x1:x2]

            # OpenCV stores colours as BGR; MediaPipe expects RGB.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic_session.process(rgb_frame)
            video_features.append(extract_frame_landmarks(results, image_size=(frame.shape[1], frame.shape[0])))
    except Exception as e:
        print(f"[WARN] MediaPipe processing error on '{video_path}': {e}. Skipping...")
        return np.empty((0, FEATURE_DIM), dtype=np.float32)
    finally:
        # Always close the video file, whether or not an error happened.
        cap.release()

    if not video_features:
        return np.empty((0, FEATURE_DIM), dtype=np.float32)

    return np.nan_to_num(np.array(video_features, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


# ==============================================================================
# SEQUENCE PREPROCESSING (shared by training and live inference)
# ==============================================================================
def _hand_present(seq, offset):
    """True/False per frame: is the hand whose block starts at `offset` present? (reads its presence flag)"""
    return seq[:, offset] > 0.5


def _body_present(seq):
    """True/False per frame: was the body found? (a missing body is stored as all zeros)"""
    return np.any(np.abs(seq[:, :BODY_DIM]) > 0, axis=1)


def _fill_gaps(seq, present, cols, max_gap):
    """Linearly interpolates the columns `cols` across short runs of frames where `present` is False."""
    # Indexes of the frames where the part WAS detected. Each neighbouring pair (a, b) with
    # missing frames between them is a gap; if it's short enough, draw a straight line from frame a to frame b.
    idx = np.flatnonzero(present)
    for a, b in zip(idx[:-1], idx[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            # t goes 1/(gap+1), 2/(gap+1), ... : how far along the gap each missing frame is (0 = at a, 1 = at b).
            t = (np.arange(1, gap + 1) / (gap + 1))[:, None]
            seq[a + 1:b, cols] = (1.0 - t) * seq[a, cols] + t * seq[b, cols]


def fill_missing_landmarks(features, max_gap=MAX_GAP_FILL_FRAMES):
    """
    MediaPipe often loses a hand for a frame or two mid-sign (motion blur, overlap). Without this, those frames
    read as 'hand vanished' (a jump to all-zeros and back), which looks like large fake motion. Short gaps are
    interpolated; longer absences stay as zeros (= hand genuinely not in view).
    """
    seq = np.array(features, dtype=np.float32, copy=True)
    # Too short to have a gap in the middle.
    if len(seq) < 3:
        return seq
    _fill_gaps(seq, _body_present(seq), slice(0, BODY_DIM), max_gap)
    for offset in HAND_OFFSETS:
        _fill_gaps(seq, _hand_present(seq, offset), slice(offset, offset + HAND_DIM), max_gap)
    return seq


def trim_to_hands(features, min_frames=MIN_ACTIVE_FRAMES, pad=EDGE_PAD_FRAMES):
    """
    Drops leading/trailing frames in which no hand is visible (before the signer raises their hands and after
    they drop them). Everything in between is kept -- including holds, which carry the meaning of static signs
    such as fingerspelled letters (v1's velocity filter removed those). Falls back to the full sequence if the
    hands-visible span is shorter than min_frames.
    """
    if len(features) < min_frames:
        return features
    # Frames where at least one hand is visible ('|' = OR); keep from the first to the last such frame,
    # plus `pad` frames either side.
    hands = _hand_present(features, LEFT_HAND_OFFSET) | _hand_present(features, RIGHT_HAND_OFFSET)
    idx = np.flatnonzero(hands)
    if len(idx) == 0:
        return features
    start, end = max(0, idx[0] - pad), min(len(features), idx[-1] + 1 + pad)
    if end - start < min_frames:
        return features
    return features[start:end]


def resample_sequence(features, target_frames=TARGET_FRAMES):
    """
    Resamples a (T, D) sequence to exactly (target_frames, D) with linear interpolation along time.
    For the FEATURE_DIM layout, presence flags are kept binary: a hand counts as present in a resampled frame
    when it was present in the nearest source frame (otherwise its whole block is zero).
    """
    features = np.asarray(features)
    current_frames = len(features)

    if current_frames == 0:
        feat_cols = features.shape[1] if features.ndim == 2 else FEATURE_DIM
        return np.zeros((target_frames, feat_cols), dtype=np.float32)

    if current_frames == target_frames:
        return features.astype(np.float32)

    if current_frames < 2:
        return np.repeat(features[:1], target_frames, axis=0).astype(np.float32)

    # Put the old and new frames on the same 0..1 timeline, then read the old sequence at the new
    # time points, blending neighbouring frames (linear interpolation).
    x_old = np.linspace(0, 1, num=current_frames)
    x_new = np.linspace(0, 1, num=target_frames)
    out = interp1d(x_old, features, axis=0, kind='linear')(x_new).astype(np.float32)

    # Blending would turn presence flags into in-between values like 0.5 and smear a hand that
    # appears/disappears. So copy presence from the nearest original frame and zero absent parts.
    if features.shape[1] == FEATURE_DIM:
        nearest = np.rint(x_new * (current_frames - 1)).astype(int)
        for offset in HAND_OFFSETS:
            present = features[nearest, offset] > 0.5
            out[~present, offset:offset + HAND_DIM] = 0.0
            out[present, offset] = 1.0
        body_absent = ~_body_present(features)[nearest]
        out[body_absent, :BODY_DIM] = 0.0
    return out


def preprocess_sequence(raw_features, target_frames=TARGET_FRAMES):
    """
    The ONE preprocessing pipeline from raw per-frame features to model input (target_frames, FEATURE_DIM):
    fill short dropouts -> trim hands-free edges -> resample. Training extraction and P4_run_system.py's live
    window both call this, so the model always sees identically prepared input.
    """
    seq = np.asarray(raw_features, dtype=np.float32)
    if seq.ndim != 2 or len(seq) == 0:
        return np.zeros((target_frames, FEATURE_DIM), dtype=np.float32)
    # 1) fill short gaps  2) cut hand-free edges  3) stretch/squeeze to target_frames
    seq = fill_missing_landmarks(seq)
    seq = trim_to_hands(seq)
    seq = resample_sequence(seq, target_frames=target_frames)
    return np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# ==============================================================================
# GEOMETRIC TRANSFORMS (used by P4_train_model.py for data augmentation)
# ==============================================================================
# Mirroring turns the left shoulder into the right one, etc. This list says, for each of our 11 body points,
# which point it becomes after a mirror (built once from BODY_MIRROR_PAIRS when the file is imported).
_BODY_MIRROR_PERM = list(range(len(BODY_POINTS)))
for _a, _b in BODY_MIRROR_PAIRS:
    _ia, _ib = BODY_POINTS.index(_a), BODY_POINTS.index(_b)
    _BODY_MIRROR_PERM[_ia], _BODY_MIRROR_PERM[_ib] = _ib, _ia


def mirror_sequence(seq):
    """
    Left/right mirror image of a (T, FEATURE_DIM) sequence: what a left-handed signer's version of the same sign
    looks like. Flips x, swaps left/right body points and swaps the two hand blocks.
    """
    seq = np.asarray(seq, dtype=np.float32)
    out = seq.copy()
    body = seq[:, :BODY_DIM].reshape(len(seq), len(BODY_POINTS), 2)[:, _BODY_MIRROR_PERM].copy()
    # Mirror = negate every x value (y stays the same).
    body[..., 0] *= -1.0
    out[:, :BODY_DIM] = body.reshape(len(seq), BODY_DIM)

    def flip(block):
        """Mirrors one hand block: negates the wrist x and every handshape x (every 3rd value from index 3)."""
        block = block.copy()
        block[:, 1] *= -1.0          # wrist x in the body frame
        block[:, 3::3] *= -1.0       # handshape x
        return block

    left = seq[:, LEFT_HAND_OFFSET:LEFT_HAND_OFFSET + HAND_DIM]
    right = seq[:, RIGHT_HAND_OFFSET:RIGHT_HAND_OFFSET + HAND_DIM]
    # In a mirror, the right hand becomes the left hand and vice versa.
    out[:, LEFT_HAND_OFFSET:LEFT_HAND_OFFSET + HAND_DIM] = flip(right)
    out[:, RIGHT_HAND_OFFSET:RIGHT_HAND_OFFSET + HAND_DIM] = flip(left)
    return out


def _rotate_xy(xy, cos_a, sin_a):
    """Rotates (x, y) points in place around (0, 0) using the standard 2-D rotation formula."""
    x, y = xy[..., 0].copy(), xy[..., 1].copy()
    xy[..., 0] = cos_a * x - sin_a * y
    xy[..., 1] = sin_a * x + cos_a * y


def transform_sequence(seq, scale=1.0, angle_deg=0.0):
    """
    Small camera changes: rotates everything (as if the camera were tilted) and scales body/wrist positions
    (as if shoulder width were measured slightly differently). Missing parts stay exactly zero.
    """
    out = np.array(seq, dtype=np.float32, copy=True)
    a = np.deg2rad(angle_deg)
    cos_a, sin_a = float(np.cos(a)), float(np.sin(a))

    body = out[:, :BODY_DIM].reshape(len(out), len(BODY_POINTS), 2)
    _rotate_xy(body, cos_a, sin_a)
    # Scale only positions (body + wrist). Handshapes are already divided by hand size, so scaling them
    # would mean nothing; they are only rotated.
    body *= scale
    out[:, :BODY_DIM] = body.reshape(len(out), BODY_DIM)

    for offset in HAND_OFFSETS:
        wrist = out[:, offset + 1:offset + 3]
        _rotate_xy(wrist, cos_a, sin_a)
        out[:, offset + 1:offset + 3] = wrist * scale
        shape = out[:, offset + 3:offset + HAND_DIM].reshape(len(out), 21, 3)
        xy = shape[..., :2].copy()
        _rotate_xy(xy, cos_a, sin_a)
        shape[..., :2] = xy
        out[:, offset + 3:offset + HAND_DIM] = shape.reshape(len(out), 63)
    return out


def ensure_tables_exist(cursor):
    """Ensures training_dataset and its required columns/indexes exist even on legacy databases."""
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS training_dataset (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        clip_id INTEGER,
        video_path TEXT UNIQUE,
        label TEXT NOT NULL,
        num_frames INTEGER,
        extracted_features_path TEXT,
        npy_path TEXT,
        split TEXT NOT NULL DEFAULT 'train'
    );""")

    # Older databases may lack some columns: add any missing ones (existing data is kept).
    existing_cols = {
        row[1] for row in cursor.execute("PRAGMA table_info(training_dataset);").fetchall()
    }
    required_columns = {
        'video_path': "TEXT",
        'label': "TEXT",
        'num_frames': "INTEGER",
        'clip_id': "INTEGER",
        'extracted_features_path': "TEXT",
        'npy_path': "TEXT",
        'split': "TEXT NOT NULL DEFAULT 'train'"
    }
    for col_name, col_def in required_columns.items():
        if col_name not in existing_cols:
            cursor.execute(f"ALTER TABLE training_dataset ADD COLUMN {col_name} {col_def};")
    # Remove duplicate rows (keep the newest per video), then make video_path unique so they can't come back.

    cursor.execute("""
        DELETE FROM training_dataset
        WHERE id NOT IN (
            SELECT MAX(id)
            FROM training_dataset
            GROUP BY video_path
        );
    """)
    cursor.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_training_dataset_video_path
        ON training_dataset(video_path);
    """)
    # An index on 'split' makes 'give me every train clip' lookups fast.
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_dataset_split ON training_dataset(split);")


def prune_orphaned_db_rows(cursor):
    """Removes training_dataset entries whose source video file no longer exists on disk."""
    rows = cursor.execute("SELECT id, video_path FROM training_dataset").fetchall()
    # Rows whose video was deleted or moved; removing them stops training from looking for files that are gone.
    missing_ids = [(row_id,) for row_id, vpath in rows if not vpath or not os.path.exists(vpath)]
    if missing_ids:
        cursor.executemany("DELETE FROM training_dataset WHERE id = ?", missing_ids)
        print(f"[INFO] Pruned {len(missing_ids)} orphaned database row(s) whose video files were removed.")


def upsert_training_record(cursor, video_path, label, num_frames, feature_path, split_tag):
    """Adds the video's row to training_dataset, or updates it if that video is already listed ('upsert')."""
    cursor.execute("""
        INSERT INTO training_dataset
            (video_path, label, num_frames, extracted_features_path, npy_path, split)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(video_path) DO UPDATE SET
            label = excluded.label,
            num_frames = excluded.num_frames,
            extracted_features_path = excluded.extracted_features_path,
            npy_path = excluded.npy_path,
            split = excluded.split;
    """, (video_path, label, num_frames, feature_path, feature_path, split_tag))


def resolve_split_tag(cursor, video_file):
    """Parses <tag> from <sign>_<number>_<tag>.mp4, with safe DB fallback for legacy names."""
    # e.g. 'hello_0012_train.mp4' -> ['hello', '0012', 'train']; the last part is the split.
    stem_parts = os.path.splitext(video_file)[0].split('_')
    if len(stem_parts) >= 3 and stem_parts[-1].lower() in ('train', 'val', 'test'):
        return stem_parts[-1].lower()

    # Older file names: look the video up in the MS-ASL table instead (YouTube IDs are 11 characters long).
    yt_id = stem_parts[0]
    try:
        if len(yt_id) == 11:
            cursor.execute("""
                SELECT split FROM video_clips
                WHERE file_title = ? OR url LIKE ?
                LIMIT 1
            """, (video_file, f"%{yt_id}%"))
        else:
            cursor.execute("""
                SELECT split FROM video_clips
                WHERE file_title = ?
                LIMIT 1
            """, (video_file,))
        result = cursor.fetchone()
        if result and result[0]:
            split = str(result[0]).strip().lower()
            # Map other spellings to the three names used everywhere else.
            return {'validation': 'val', 'valid': 'val', 'training': 'train'}.get(split, split)
    except sqlite3.OperationalError:
        pass

    return None


def build_feature_output_path(label_dir, video_file):
    """Prevents filename collisions in extracted_features/ across different sign directories."""
    stem = os.path.splitext(video_file)[0]
    # Add the sign name in front unless the file name already starts with it, so two signs' 'clip_1.mp4'
    # can never overwrite each other's feature file. The _v2 suffix ties the file to FEATURE_VERSION.
    if stem.lower().startswith(f"{label_dir.lower()}_"):
        feature_filename = f"{stem}_features_v{FEATURE_VERSION}.npy"
    else:
        feature_filename = f"{label_dir}_{stem}_features_v{FEATURE_VERSION}.npy"
    return os.path.join(FEATURES_DIR, feature_filename)


def load_box_index():
    """'<sign folder>/<video file>' -> MS-ASL signer box, from the sidecar file P4_get_msasl.py maintains."""
    if not os.path.exists(BOX_INDEX_PATH):
        return {}
    try:
        with open(BOX_INDEX_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError) as e:
        print(f"[WARN] Could not read {BOX_INDEX_PATH} ({e}). Videos will be processed uncropped.")
        return {}


def count_old_feature_files():
    """Feature files written by older FEATURE_VERSIONs (never read any more; safe to delete)."""
    if not os.path.isdir(FEATURES_DIR):
        return 0
    current = f"_features_v{FEATURE_VERSION}.npy"
    return sum(1 for f in os.listdir(FEATURES_DIR) if f.endswith('.npy') and not f.endswith(current))


def is_valid_cached_npy(npy_path):
    """Verifies an existing .npy file is readable, finite, and matches (TARGET_FRAMES, FEATURE_DIM)."""
    if not os.path.exists(npy_path):
        return False
    try:
        arr = np.load(npy_path)
        return arr.shape == (TARGET_FRAMES, FEATURE_DIM) and bool(np.isfinite(arr).all())
    except Exception:
        # Corrupt/empty/truncated files can raise EOFError, UnpicklingError, etc. -> just re-extract.
        return False


def save_npy_atomic(output_path, array):
    """Writes a NumPy array atomically so interrupted runs cannot leave truncated .npy files."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    # Write to a temporary file first, then rename it over the real name in one step (os.replace).
    # If the computer crashes mid-write, the old file is untouched and only the temp file is lost.
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(output_path), suffix='.tmp.npy')
    os.close(fd)
    try:
        np.save(tmp_path, array)
        os.replace(tmp_path, output_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def register_and_process_dataset(verbose_skips=True):
    """
    Extracts/caches (TARGET_FRAMES x FEATURE_DIM) features for every video in media_dataset/ and syncs the
    training_dataset table. Already-extracted videos are only re-synced to the database.

    verbose_skips: print a line for every already-extracted / untagged video (set False when called
    from the training script to keep its output readable on large datasets).
    """
    if not os.path.exists(DATASET_DIR):
        os.makedirs(DATASET_DIR, exist_ok=True)
        print(f"[WARN] Created empty dataset directory at {DATASET_DIR}. Add sign folders and videos before running extraction.")
        return

    os.makedirs(FEATURES_DIR, exist_ok=True)

    # Open the database and make sure its table is ready; also drop rows for videos that no longer exist.
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    try:
        cursor = conn.cursor()
        ensure_tables_exist(cursor)
        prune_orphaned_db_rows(cursor)
        conn.commit()

        # Counters for the summary printed at the end.
        extraction_available = True
        no_split_count = 0
        unextracted_count = 0
        failed_count = 0
        extracted_count = 0

        # Signer boxes (from P4_get_msasl.py) let us crop each MS-ASL video to the signer before tracking.
        box_index = load_box_index()
        if box_index:
            print(f"[INFO] Signer bounding boxes available for {len(box_index)} video(s); those are cropped before tracking.")
        else:
            print("[INFO] No signer bounding boxes found (media_dataset/.msasl_boxes.json). For MS-ASL clips, run "
                  "'python P4_get_msasl.py --boxes-only' first so videos are cropped to the signer.")
        old_files = count_old_feature_files()
        if old_files:
            print(f"[INFO] {old_files} feature file(s) from an older feature version are in {FEATURES_DIR}. "
                  "They are no longer used and can be deleted.")

        # One MediaPipe tracker is reused for every video (creating one is slow). Loop: sign folder -> video file.
        with HolisticSession(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic_session:
            for label_dir in sorted(os.listdir(DATASET_DIR)):
                label_path = os.path.join(DATASET_DIR, label_dir)
                if not os.path.isdir(label_path) or label_dir.startswith('.'):
                    continue

                for video_file in sorted(os.listdir(label_path)):
                    if not video_file.lower().endswith(VALID_VIDEO_EXTS):
                        continue

                    video_path = os.path.join(label_path, video_file)
                    output_feature_path = build_feature_output_path(label_dir, video_file)

                    # train / val / test -- a video with no split can't be used, so it's skipped.
                    split_tag = resolve_split_tag(cursor, video_file)
                    if not split_tag:
                        no_split_count += 1
                        if verbose_skips:
                            print(f"[WARN] No matching split metadata for: {video_file}. Skipping processing...")
                        continue

                    # If valid features of the current version already exist, re-sync DB row immediately
                    if is_valid_cached_npy(output_feature_path):
                        upsert_training_record(cursor, video_path, label_dir, TARGET_FRAMES, output_feature_path, split_tag)
                        conn.commit()
                        if verbose_skips:
                            print(f"Skipping {video_file} - valid v{FEATURE_VERSION} features already extracted (DB synced).")
                        continue

                    # If MediaPipe couldn't be started (wrong version), keep going so already-extracted videos still get
                    # synced, but count the ones we couldn't process.
                    if not extraction_available:
                        unextracted_count += 1
                        continue
                    try:
                        holistic_session.reset_or_recreate()
                    except ImportError as e:
                        print(f"[ERROR] {e}")
                        print("[WARN] Feature extraction is unavailable; continuing with already-extracted features only.")
                        extraction_available = False
                        unextracted_count += 1
                        continue

                    print(f"Processing media: [{label_dir}] -> {video_file} (Split: {split_tag})...")
                    try:
                        box = box_index.get(f"{label_dir}/{video_file}")
                        # None if this video has no signer box (e.g. WLASL clips) -> processed uncropped.
                        raw_features = extract_video_landmarks(video_path, holistic_session, box=box)
                        if len(raw_features) == 0:
                            print(f"[WARN] No frames extracted from {video_file}. Skipping...")
                            continue

                        # (frames, 154) -> exactly (30, 154), then save it and record it in the database.
                        fixed_features = preprocess_sequence(raw_features, target_frames=TARGET_FRAMES)

                        save_npy_atomic(output_feature_path, fixed_features)
                        upsert_training_record(cursor, video_path, label_dir, len(fixed_features), output_feature_path, split_tag)
                        conn.commit()
                        extracted_count += 1
                    except Exception as exc:
                        # A disk/permission error, SQLite lock, or any other unexpected failure on ONE
                        # clip must never abort an hours-long batch run; log it and keep going.
                        print(f"[ERROR] Failed to process {video_file}: {type(exc).__name__}: {exc}. Continuing...")
                        failed_count += 1

        if extracted_count:
            print(f"[INFO] Extracted features for {extracted_count} video(s) this run.")
        if no_split_count and not verbose_skips:
            print(f"[WARN] {no_split_count} video(s) skipped: no train/val/test tag in the filename or video_clips table.")
        if unextracted_count:
            print(f"[WARN] {unextracted_count} video(s) were NOT extracted and will be missing from training.")
        if failed_count:
            print(f"[WARN] {failed_count} video(s) failed to process due to an unexpected error and were skipped.")
    finally:
        conn.close()

    print(f"\nFeature extraction complete (v{FEATURE_VERSION}: {TARGET_FRAMES} frames x {FEATURE_DIM} values per clip).")


if __name__ == "__main__":
    register_and_process_dataset()