"""
P4_train_model.py -- trains the sign-recognition neural network and saves it as asl_model.keras.

Steps:
  1. Makes sure every video has its features extracted (calls P4_extract_features.py; new videos only).
  2. Loads the train and validation clips listed in saign_vision.db (the test clips are kept for P4_benchmark.py).
  3. Leaves out signs with too few training clips (MIN_TRAIN_CLIPS_PER_CLASS).
  4. Builds the model: two LSTM layers (they read the 30 frames in order and learn motion), an attention layer
     (lets the model focus on the most informative frames), then a small classifier that outputs one
     probability per sign.
  5. Trains it on randomly varied copies of the training clips (mirror, tilt, speed, body proportions, jitter)
     so it learns the SIGN rather than memorising the few people in the training videos. Training stops on its
     own once validation results stop improving, and the best version is kept.
  6. Saves asl_model.keras plus classes.json (the sign names in the model's output order).

Run:  python P4_train_model.py   (then P4_benchmark.py to measure it, P4_run_system.py to use it live)
"""
import json
import math
import os
import sqlite3
import sys
from collections import Counter
import numpy as np
# Keras builds and trains the neural network; scikit-learn's LabelEncoder turns sign names into numbers.

# --- Model Training & Preprocessing Imports ---
from keras.models import Model
from keras.layers import (Input, LSTM, Dense, Dropout, Attention, GlobalAveragePooling1D,
                          LayerNormalization)
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.optimizers import Adam
from keras.regularizers import l2
from keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder

# The class we inherit from to feed batches to Keras is called PyDataset in Keras 3 and Sequence in older versions.
try:  # Keras 3
    from keras.utils import PyDataset as _BatchSource
except ImportError:  # Keras 2 / tf.keras
    from keras.utils import Sequence as _BatchSource

# --- System & Path Configurations ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:  # make the sibling P4_extract_features.py importable from any working dir
    sys.path.insert(0, SCRIPT_DIR)

# Feature extraction/caching lives in ONE place: P4_extract_features.py
from P4_extract_features import (  # noqa: E402
    register_and_process_dataset,
    DB_PATH,
    DATASET_DIR,
    FEATURES_DIR,
    TARGET_FRAMES,
    FEATURE_DIM,
    mirror_sequence,
    resample_sequence,
    transform_sequence,
    HAND_OFFSETS,
    HAND_DIM,
    BODY_DIM,
)

MODEL_PATH = os.path.join(SCRIPT_DIR, 'asl_model.keras')
CLASSES_PATH = os.path.join(SCRIPT_DIR, 'classes.json')

# --- Training options ---
# Signs with fewer TRAINING clips than this are left out of the model: with 1-4 examples the model can only
# memorise them, and they drag accuracy on every other sign down. Download more clips for them (the list is
# printed) or set this to 1 to train on everything.
MIN_TRAIN_CLIPS_PER_CLASS = 5
# BATCH_SIZE: clips per training step. MAX_EPOCHS: upper limit on passes over the data (early stopping
# usually ends sooner). EARLY_STOP_PATIENCE: epochs without improvement before stopping. SEED: makes runs repeatable.
BATCH_SIZE = 32
MAX_EPOCHS = 200
EARLY_STOP_PATIENCE = 25
LEARNING_RATE = 1e-3
SEED = 42

# Data augmentation (training batches only; validation always sees the real clips). Each time a clip is
# drawn it gets a fresh random variation, so the model can't simply memorise the few clips it has.
AUG_MIRROR_PROB = 0.5              # left/right mirror = a left-handed signer
AUG_ROTATE_DEG = 10.0              # camera tilt, +/- degrees
AUG_SCALE_RANGE = (0.9, 1.1)       # body-size estimate error
AUG_TIME_CROP_MIN = 0.8            # keep a random 80-100% stretch of the clip (speed/timing variation)
AUG_NOISE_STD = 0.01               # landmark jitter (only on body parts that are present)
# Validation clips are signed by DIFFERENT people than the training clips, so the model has to cope with other
# body and hand proportions and signing styles. These two stretch width and height independently to imitate that:
AUG_BODY_STRETCH = (0.88, 1.12)    # body points / hand positions: wider or narrower, longer or shorter arm reach
AUG_HAND_STRETCH = (0.92, 1.08)    # handshape points: longer/shorter or wider/narrower hands and fingers

# Weight decay on the dense layers: keeps the model from leaning on a few very specific features (memorising).
L2_WEIGHT_DECAY = 1e-4

# After the normal run has found the best number of epochs using the validation split, train a fresh model on
# train + validation clips together for that many epochs and save THAT one (about 20-25% more data per sign,
# the most effective cure for overfitting). Validation accuracy can't be measured on that final model; judge it
# with P4_benchmark.py on the untouched test split. Leave False while you are still comparing settings.
FINAL_FIT_ON_TRAIN_AND_VAL = False


def resolve_npy_path(npy_path):
    """Resolves .npy file path even if the project folder was moved since extraction."""
    if not npy_path:
        return None
    if os.path.exists(npy_path):
        return npy_path
    # Normalise Windows-style separators so paths saved on another OS still resolve
    portable_path = os.path.join(FEATURES_DIR, os.path.basename(npy_path.replace('\\', '/')))
    return portable_path if os.path.exists(portable_path) else None


def load_split_data(split_name, db_path=DB_PATH):
    """Returns [(feature file path, sign name), ...] for every clip of one split ('train', 'val' or 'test')."""
    if not os.path.exists(db_path):
        return []
    conn = sqlite3.connect(db_path, timeout=30.0)
    try:
        cursor = conn.cursor()
        query = "SELECT npy_path, label FROM training_dataset WHERE LOWER(split) = ? AND npy_path IS NOT NULL AND label IS NOT NULL"
        return cursor.execute(query, (split_name.lower(),)).fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def prepare_tensors(data_list, expected_shape=(TARGET_FRAMES, FEATURE_DIM)):
    """
    Reads .npy files from disk and structures them into uniform X (features) and y (labels) arrays.
    """
    X, y = [], []
    skipped = 0
    shape_mismatches = 0

    # Load each clip's (30, 154) feature file; anything missing, unreadable or the wrong shape is skipped and counted.
    for raw_npy_path, label in data_list:
        npy_path = resolve_npy_path(raw_npy_path)
        if not npy_path:
            skipped += 1
            continue

        try:
            features = np.load(npy_path)
        except Exception as e:  # EOFError / UnpicklingError etc. from truncated files
            print(f"[WARN] Failed to load '{npy_path}': {e}. Skipping...")
            skipped += 1
            continue

        if features.shape != expected_shape:
            shape_mismatches += 1
            if shape_mismatches <= 3:
                print(f"[WARN] Shape mismatch in '{npy_path}': got {features.shape}, expected {expected_shape}. Skipping...")
            skipped += 1
            continue

        features = np.nan_to_num(features.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        X.append(features)
        y.append(label)

    if shape_mismatches > 3:
        print(f"[WARN] ... and {shape_mismatches - 3} more shape mismatch(es). These are usually features from an "
              "older feature version whose video could not be re-extracted this run.")
    if skipped > 0:
        print(f"[WARN] Skipped {skipped} missing, corrupted, or shape-mismatched feature file(s).")

    if not X:
        return np.empty((0, *expected_shape), dtype=np.float32), np.array([], dtype=str)

    # X: shape (clips, 30, 154) -- the inputs.  y: the matching sign names.
    return np.array(X, dtype=np.float32), np.array(y)


def stretch_proportions(seq, rng):
    """
    Imitates a signer with different proportions: stretches x and y of body/hand POSITIONS and of the HANDSHAPE
    by separate random factors. Presence flags and missing (all-zero) parts are left untouched.
    """
    out = np.array(seq, dtype=np.float32, copy=True)
    # Pick random stretch factors: separate x and y for the body, and for the hands.
    bx, by = rng.uniform(*AUG_BODY_STRETCH, size=2)
    hx, hy = rng.uniform(*AUG_HAND_STRETCH, size=2)
    out[:, 0:BODY_DIM:2] *= bx                       # body points are (x, y) pairs
    out[:, 1:BODY_DIM:2] *= by
    for offset in HAND_OFFSETS:
        out[:, offset + 1] *= bx                     # wrist position in the body frame
        out[:, offset + 2] *= by
        out[:, offset + 3:offset + HAND_DIM:3] *= hx  # handshape x
        out[:, offset + 4:offset + HAND_DIM:3] *= hy  # handshape y
    return out


def augment_sequence(seq, rng):
    """One random, realistic variation of a (TARGET_FRAMES, FEATURE_DIM) training clip."""
    out = seq
    # rng = random number generator. Each step below applies one random change:
    # 1) sometimes mirror the clip (left-handed version)
    if rng.random() < AUG_MIRROR_PROB:
        out = mirror_sequence(out)

    # 2) keep a random 80-100% slice of the clip and stretch it back to full length (faster/slower signing)
    keep = rng.uniform(AUG_TIME_CROP_MIN, 1.0)
    if keep < 0.999:
        length = max(2, int(round(len(out) * keep)))
        start = int(rng.integers(0, len(out) - length + 1))
        out = resample_sequence(out[start:start + length], target_frames=len(seq))

    # 3) small random tilt and size change, then 4) different body/hand proportions
    out = transform_sequence(out, scale=rng.uniform(*AUG_SCALE_RANGE),
                             angle_deg=rng.uniform(-AUG_ROTATE_DEG, AUG_ROTATE_DEG))
    out = stretch_proportions(out, rng)

    # 5) tiny random jitter -- but only where something was detected. The mask is True for present parts,
    # so missing hands stay exactly 0 and the presence flags stay exactly 0/1.
    if AUG_NOISE_STD > 0:
        noise = rng.normal(0.0, AUG_NOISE_STD, size=out.shape).astype(np.float32)
        mask = np.zeros(out.shape, dtype=bool)
        mask[:, :BODY_DIM] = np.any(np.abs(out[:, :BODY_DIM]) > 0, axis=1, keepdims=True)
        for offset in HAND_OFFSETS:
            present = out[:, offset:offset + 1] > 0.5
            mask[:, offset + 1:offset + HAND_DIM] = present          # never on the presence flag itself
        out = out + noise * mask
    return out.astype(np.float32)


class AugmentedBatches(_BatchSource):
    """Shuffled training batches with fresh random augmentation every epoch."""

    def __init__(self, X, y, batch_size=BATCH_SIZE, seed=SEED, **kwargs):
        """Stores the clips and labels and makes the first random order to visit them in."""
        try:
            super().__init__(**kwargs)
        except TypeError:  # very old keras.utils.Sequence takes no arguments
            super().__init__()
        self.X, self.y, self.batch_size = X, y, batch_size
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(X))

    def __len__(self):
        """Number of batches per epoch (rounded up so the last, smaller batch is included)."""
        return math.ceil(len(self.X) / self.batch_size)

    def __getitem__(self, index):
        """Builds batch number `index`: picks its clips and gives each a fresh random augmentation."""
        # e.g. batch 2 with batch_size 32 = clips 64..95 of the shuffled order
        ids = self.order[index * self.batch_size:(index + 1) * self.batch_size]
        batch_x = np.stack([augment_sequence(self.X[i], self.rng) for i in ids])
        return batch_x, self.y[ids]

    def on_epoch_end(self):
        """Keras calls this after every epoch: reshuffle so batches differ each time."""
        self.order = self.rng.permutation(len(self.X))


def build_model(sequence_length, feature_dim, num_classes):
    """LSTM + temporal self-attention classifier, with dropout/normalisation sized for a small dataset."""
    # Input: 30 frames x 154 numbers. Dropout randomly switches off 30-40% of values while training,
    # which forces the network not to depend on any single detail (a standard cure for memorising).
    inputs = Input(shape=(sequence_length, feature_dim))

    # Recurrent layers retain the full temporal sequence (return_sequences=True)
    x = LSTM(64, return_sequences=True)(inputs)
    x = Dropout(0.3)(x)
    x = LSTM(128, return_sequences=True)(x)
    x = Dropout(0.3)(x)

    # Self-attention weights the key frames of the sign across the window
    # Query and value are the same sequence, so every frame 'looks at' every other frame.
    x = Attention()([x, x])
    x = LayerNormalization()(x)

    # Condense the temporal sequence into a single context vector before classification
    x = GlobalAveragePooling1D()(x)
    x = Dropout(0.4)(x)
    x = Dense(64, activation='relu', kernel_regularizer=l2(L2_WEIGHT_DECAY))(x)
    x = Dropout(0.3)(x)
    # softmax: one probability per sign, all adding up to 1. The highest one is the prediction.
    outputs = Dense(num_classes, activation='softmax', kernel_regularizer=l2(L2_WEIGHT_DECAY))(x)

    model = Model(inputs=inputs, outputs=outputs)
    # Adam adjusts the weights; categorical cross-entropy measures how wrong the probabilities were.
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE), loss='categorical_crossentropy',
                  metrics=['categorical_accuracy'])
    return model


def drop_rare_classes(X, y, min_clips):
    """Removes signs with fewer than min_clips training clips. Returns (X, y, dropped {label: count})."""
    counts = Counter(y.tolist())
    dropped = {label: n for label, n in counts.items() if n < min_clips}
    if not dropped:
        return X, y, {}
    keep = np.array([label not in dropped for label in y], dtype=bool)
    return X[keep], y[keep], dropped


def print_dataset_summary(y_train_str, dropped):
    """Prints which signs were left out and how many training clips the remaining signs have."""
    counts = Counter(y_train_str.tolist())
    if dropped:
        names = ", ".join(f"{k} ({v})" for k, v in sorted(dropped.items(), key=lambda kv: kv[1]))
        print(f"[INFO] Left out {len(dropped)} sign(s) with fewer than {MIN_TRAIN_CLIPS_PER_CLASS} training clips "
              f"(clip count in brackets): {names[:600]}{' ...' if len(names) > 600 else ''}")
    if not counts:
        return
    # Smallest, middle (median) and largest number of clips per sign.
    per_class = sorted(counts.values())
    print(f"Signs trained: {len(counts)} | training clips per sign: min {per_class[0]}, "
          f"median {per_class[len(per_class) // 2]}, max {per_class[-1]}")
    print(f"Chance level (random guessing): {100.0 / len(counts):.2f}%")
    if per_class[len(per_class) // 2] < 15:
        print("[WARN] Most signs have fewer than ~15 training clips. Expect modest accuracy until more clips are "
              "downloaded (P4_get_msasl.py) or recorded.")


def save_model_and_classes(model, class_list):
    """
    Writes model + classes.json via temp files and swaps both in only after both were written, so a
    failure mid-save can't leave a new model paired with an old (or missing) class list.
    """
    tmp_model = os.path.join(SCRIPT_DIR, 'asl_model.tmp.keras')  # must keep the .keras suffix
    tmp_classes = CLASSES_PATH + '.tmp'
    try:
        model.save(tmp_model)
        with open(tmp_classes, 'w', encoding='utf-8') as f:
            json.dump(class_list, f, indent=2)
        os.replace(tmp_model, MODEL_PATH)
        os.replace(tmp_classes, CLASSES_PATH)
    finally:
        for leftover in (tmp_model, tmp_classes):
            if os.path.exists(leftover):
                try:
                    os.remove(leftover)
                except OSError:
                    pass


def main():
    """Runs the whole training process: extract -> load -> filter -> build -> train -> report -> save."""
    try:  # reproducible weight init / shuffling where supported
        from keras.utils import set_random_seed
        set_random_seed(SEED)
    except Exception:
        pass

    # Step 1: Execute feature extraction pipeline
    print("Verifying feature extraction status...")
    register_and_process_dataset(verbose_skips=False)

    # Step 2: Retrieve partitioned dataset samples for model training & evaluation
    print("\n--- Loading Dataset Splits from DB ---")
    train_data = load_split_data('train')
    val_data   = load_split_data('val')
    test_data  = load_split_data('test')

    print(f"Training clips found: {len(train_data)}")
    print(f"Validation clips found: {len(val_data)}")
    print(f"Testing clips found: {len(test_data)}")

    if len(train_data) == 0:
        print("No training data found. Add videos named <sign>_<number>_<train|val|test>.mp4 under "
              f"{DATASET_DIR}/<sign>/ (run P4_setup_db.py first if the database is missing). Exiting.")
        sys.exit(1)

    # Step 3: Convert File Paths to NumPy Matrices
    print("\nLoading NumPy features into memory...")
    X_train, y_train_str = prepare_tensors(train_data)
    X_val, y_val_str     = prepare_tensors(val_data)

    if len(X_train) == 0:
        raise RuntimeError(
            "Zero valid training feature tensors could be loaded from disk. "
            f"Verify that .npy files exist in 'extracted_features/' with shape ({TARGET_FRAMES}, {FEATURE_DIM})."
        )

    # Step 3b: Leave out signs with too few clips to learn from
    X_train, y_train_str, dropped = drop_rare_classes(X_train, y_train_str, MIN_TRAIN_CLIPS_PER_CLASS)
    print_dataset_summary(y_train_str, dropped)
    if len(X_train) == 0:
        raise RuntimeError(
            f"No sign has at least {MIN_TRAIN_CLIPS_PER_CLASS} training clips. Download/record more clips, or lower "
            "MIN_TRAIN_CLIPS_PER_CLASS at the top of P4_train_model.py."
        )

    # Step 4: One-Hot Encode Trained String Labels
    # Sign names -> numbers (alphabetical: 0, 1, 2, ...) -> 'one-hot' rows such as [0, 0, 1, 0, ...],
    # the format the softmax output is compared against.
    label_encoder = LabelEncoder()
    label_encoder.fit(y_train_str)
    train_label_set = set(label_encoder.classes_.tolist())

    num_classes = len(label_encoder.classes_)
    if num_classes < 2:
        print(f"[WARN] Only {num_classes} unique sign class found in training split. Add at least 2 classes for meaningful classification.")

    y_train = to_categorical(label_encoder.transform(y_train_str), num_classes=num_classes)

    if len(X_val) > 0:
        # The model can't predict a sign it never trained on, so such validation clips are removed.
        known_val_mask = np.array([lbl in train_label_set for lbl in y_val_str], dtype=bool)
        unseen_val_labels = sorted(set(y_val_str[~known_val_mask].tolist()))
        if unseen_val_labels:
            print(
                f"[WARN] Excluding {int((~known_val_mask).sum())} validation sample(s) across "
                f"{len(unseen_val_labels)} class(es) with 0 training clips: {unseen_val_labels[:10]}"
            )
            X_val = X_val[known_val_mask]
            y_val_str = y_val_str[known_val_mask]

    has_validation = len(X_val) > 0
    if has_validation:
        y_val = to_categorical(label_encoder.transform(y_val_str), num_classes=num_classes)
        validation_tuple = (X_val, y_val)
        monitor_metric = 'val_loss'
    else:
        print("[WARN] No valid validation tensors matching trained classes found. Monitoring training 'loss'.")
        # Without validation clips we can only watch the training loss.
        validation_tuple = None
        monitor_metric = 'loss'

    sequence_length = X_train.shape[1]  # TARGET_FRAMES
    feature_dim = X_train.shape[2]      # FEATURE_DIM

    # Step 5: Define LSTM + Temporal Attention Architecture
    print("\n--- Building LSTM + Attention Neural Network ---")
    model = build_model(sequence_length, feature_dim, num_classes)

    # Step 6: Callbacks -- stop when validation stops improving, and lower the learning rate on plateaus
    callbacks = [
        # Stop after EARLY_STOP_PATIENCE epochs without improvement and roll back to the best epoch's weights.
        EarlyStopping(monitor=monitor_metric, patience=EARLY_STOP_PATIENCE, restore_best_weights=True, verbose=1),
        # After 8 epochs without improvement, halve the learning rate (smaller, more careful steps).
        ReduceLROnPlateau(monitor=monitor_metric, factor=0.5, patience=8, min_lr=1e-5, verbose=1),
    ]

    # Step 7: Train the Model on freshly augmented batches every epoch
    print("\n--- Commencing Training ---")
    history = model.fit(
        AugmentedBatches(X_train, y_train, batch_size=BATCH_SIZE, seed=SEED),
        validation_data=validation_tuple,
        epochs=MAX_EPOCHS,
        callbacks=callbacks,
    )

    # Train vs validation accuracy tells you what to fix next:
    #   train high + val low -> not enough / not varied enough data;  both low -> features or model.
    train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)[:2]
    print(f"\nBest-weights training accuracy:   {train_acc * 100:.2f}% (loss {train_loss:.4f})")
    if has_validation:
        val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)[:2]
        print(f"Best-weights validation accuracy: {val_acc * 100:.2f}% (loss {val_loss:.4f})")
        gap = train_acc - val_acc
        if gap > 0.15:
            print(f"[INFO] Train/validation gap of {gap * 100:.0f} points: the model fits the training signers better "
                  "than new ones (overfitting). More clips per sign, from more different signers, helps most; "
                  "FINAL_FIT_ON_TRAIN_AND_VAL adds the validation clips to the final model.")

    # Step 7b (optional): retrain on train + validation for the best epoch count found above
    if FINAL_FIT_ON_TRAIN_AND_VAL and has_validation:
        # The epoch with the lowest validation loss (+1 because epochs are counted from 1).
        val_losses = history.history.get('val_loss') or []
        best_epochs = int(np.argmin(val_losses)) + 1 if val_losses else None
        if best_epochs:
            print(f"\n--- Final fit: fresh model on train + validation clips for {best_epochs} epoch(s) ---")
            X_all = np.concatenate([X_train, X_val])
            y_all = np.concatenate([y_train, y_val])
            try:
                from keras.utils import set_random_seed
                set_random_seed(SEED)
            except Exception:
                pass
            # Brand-new, untrained model, trained for exactly that many epochs on train + validation together.
            model = build_model(sequence_length, feature_dim, num_classes)
            model.fit(
                AugmentedBatches(X_all, y_all, batch_size=BATCH_SIZE, seed=SEED),
                epochs=best_epochs,
                callbacks=[ReduceLROnPlateau(monitor='loss', factor=0.5, patience=8, min_lr=1e-5, verbose=1)],
            )


    # Step 8: Save Model & Frozen Class Index Mapping (atomically)
    # classes.json stores the sign names in the same order as the model's outputs.
    save_model_and_classes(model, label_encoder.classes_.tolist())

    print(f"\nModel successfully saved to {MODEL_PATH}")
    print(f"Class label mapping ({num_classes} classes) saved to {CLASSES_PATH}")


if __name__ == "__main__":
    main()