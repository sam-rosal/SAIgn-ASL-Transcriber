"""
P4_setup_db.py -- one-time setup for the SAIgn project (safe to re-run at any time).

What it does:
  1. Creates the folders the other scripts use: media_dataset/ (videos, one sub-folder per sign) and
     extracted_features/ (the landmark files made from those videos).
  2. Creates the SQLite database saign_vision.db and its tables (only the ones that don't exist yet):
       video_clips            -- MS-ASL metadata (filled by P4_ingest_msasl.py)
       gesture_mappings       -- per-sign display name + minimum confidence used by the live app
       expression_thresholds  -- how much each facial movement must change to count (emotion detection)
       training_dataset       -- one row per video: its sign, split (train/val/test) and feature file
  3. Adds a gesture_mappings row for every sign folder in media_dataset/.
  4. Installs the default emotion thresholds (without overwriting values you've tuned yourself).

Run:  python P4_setup_db.py                       (normal)
      python P4_setup_db.py --reset-expressions   (put the emotion thresholds back to the defaults)
"""
# Standard-library modules only: sqlite3 for the database, os for paths/folders, sys to read command-line flags.
import sqlite3
import os
import sys

# Defining the database path using the file name
# Every path is built from this script's own folder, so it works no matter which folder you run it from.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(SCRIPT_DIR, 'saign_vision.db')

# Defining the structured folders for organizing raw media dataset and extracted landmarks
DATASET_DIR = os.path.join(SCRIPT_DIR, 'media_dataset')
FEATURES_DIR = os.path.join(SCRIPT_DIR, 'extracted_features')

# Bump this whenever the seed values/units below change. A bump overwrites expression_thresholds ONCE;
# on every other run existing rows (including your hand-tuned values) are preserved.
# Must match EXPRESSION_SEED_VERSION in P4_run_system.py.
EXPRESSION_SEED_VERSION = 3

# v3: thresholds are CHANGES from YOUR OWN neutral face, which P4_run_system.py measures during the first second
# or so of recognition (the Recalibrate button or R re-measures it). Units: fractions of face size (outer-eye-corner distance,
# ~9 cm on an adult, so 0.03 is roughly 3 mm). The direction of each change is set in P4_run_system.py
# (FACE_FEATURES), and which movements make up each emotion in EMOTION_RULES. Absolute thresholds (v2) misfired on real faces -- a resting face could read "Confused".
# Lower a value to make that label trigger more easily, raise it to make it harder. Re-running setup won't
# overwrite values you change in the expression_thresholds table.
# Each row: (internal name, label shown in the app, threshold). The internal names are the ones
# P4_run_system.py looks up; the label is what appears on screen, so you can rename it freely.
EXPRESSIONS_SEED = [
    ('mouthSmileLeft', 'Happy', 0.035),              # mouth corner rises
    ('mouthSmileRight', 'Happy', 0.035),
    ('browInnerUp', 'Surprised', 0.05),              # inner brows rise
    ('browSquint', 'Confused / Question', 0.05),     # brows lower strongly (furrowed; ASL wh-question marker)
    ('browLowerer', 'Angry', 0.03),                  # brows lower a little
    ('mouthFrownLeft', 'Sad / Concerned', 0.03),     # mouth corner drops
    ('mouthFrownRight', 'Sad / Concerned', 0.03),
    ('noseSneerLeft', 'Disgust', 0.025),             # nose-to-upper-lip distance shrinks
    ('noseSneerRight', 'Disgust', 0.025),
    ('jawOpen', 'Shocked / Gasping', 0.12),          # lips part / jaw drops
    ('eyeWideLeft', 'Fearful / Startled', 0.035),    # eyes open wider
    ('eyeWideRight', 'Fearful / Startled', 0.035),
    ('mouthPucker', 'Skeptical / Doubtful', 0.08),   # mouth narrows
    ('eyeSquintLeft', 'Suspicious / Wincing', 0.035),   # eyes narrow
    ('eyeSquintRight', 'Suspicious / Wincing', 0.035),
    ('faceNeutral', 'Neutral', 0.000),               # shown when nothing else triggers
]


def seed_expression_thresholds(cursor, force=False):
    """Seeds expression thresholds without clobbering user edits (see EXPRESSION_SEED_VERSION)."""
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS app_meta (
            key TEXT PRIMARY KEY,
            value TEXT
        );""")
    # Which version of the default thresholds is already installed? (0 = none yet)
    row = cursor.execute("SELECT value FROM app_meta WHERE key = 'expression_seed_version';").fetchone()
    stored = int(row[0]) if row and str(row[0]).strip().isdigit() else 0

    # Newer defaults (or --reset-expressions): overwrite every threshold with the defaults, once.
    if force or stored < EXPRESSION_SEED_VERSION:
        cursor.executemany("""
            INSERT OR REPLACE INTO expression_thresholds (blendshape_name, display_name, activation_threshold)
            VALUES (?, ?, ?);
        """, EXPRESSIONS_SEED)
        cursor.execute(
            "INSERT OR REPLACE INTO app_meta (key, value) VALUES ('expression_seed_version', ?);",
            (str(EXPRESSION_SEED_VERSION),)
        )
        print(f"Expression thresholds installed (seed v{EXPRESSION_SEED_VERSION}).")
    else:
        # Already up to date: only ADD rows that are missing ('OR IGNORE' skips existing ones, keeping your edits).
        cursor.executemany("""
            INSERT OR IGNORE INTO expression_thresholds (blendshape_name, display_name, activation_threshold)
            VALUES (?, ?, ?);
        """, EXPRESSIONS_SEED)
        print("Expression thresholds already up to date; existing values preserved "
              "(use --reset-expressions to restore defaults).")


def ensure_training_dataset_columns(cursor):
    """Migrates older training_dataset tables so required columns and unique indexes exist."""
    # Older databases may be missing some columns -- read the column names that exist now...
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
    # ...and add any that are missing (existing data is kept).
    for col_name, col_def in required_columns.items():
        if col_name not in existing_cols:
            cursor.execute(f"ALTER TABLE training_dataset ADD COLUMN {col_name} {col_def};")

    # Deduplicate legacy rows before enforcing UNIQUE index on video_path
    # (keeps the newest row -- highest id -- for each video file; the UNIQUE index below then stops new duplicates)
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


def init_system():
    """Creates the folders, the database tables and the default rows. Safe to run repeatedly."""
    # 1. Create Directories
    os.makedirs(DATASET_DIR, exist_ok=True)
    os.makedirs(FEATURES_DIR, exist_ok=True)

    # 2. Setup SQLite Tables
    # Opens the database file (creating it if needed). timeout=30 means: if another script is using it,
    # wait up to 30 seconds instead of failing straight away.
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    try:
        cursor = conn.cursor()

        # Enable foreign key enforcement in SQLite
        # SQLite ignores links between tables unless this is switched on for the connection.
        cursor.execute("PRAGMA foreign_keys = ON;")

        # Parent MS-ASL Metadata Table (must exist before child foreign key inserts)
        # 'IF NOT EXISTS' means re-running this never wipes a table that's already there. One row per MS-ASL clip.
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS video_clips (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            clean_text TEXT,
            label INTEGER,
            signer_id INTEGER,
            signer INTEGER,
            start_time REAL,
            end_time REAL,
            start_frame INTEGER,
            end_frame INTEGER,
            url TEXT,
            file_title TEXT,
            split TEXT,
            box_ymin REAL,
            box_xmin REAL,
            box_ymax REAL,
            box_xmax REAL
        );""")

        # Gesture Mapping Table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS gesture_mappings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            raw_label TEXT UNIQUE NOT NULL,
            display_name TEXT NOT NULL,
            min_score REAL DEFAULT 0.4
        );""")

        # Facial Blendshape Expression Thresholds Table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS expression_thresholds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            blendshape_name TEXT UNIQUE NOT NULL,
            display_name TEXT NOT NULL,
            activation_threshold REAL NOT NULL
        );""")

        # Training Dataset Table
        # One row per downloaded video. clip_id points back to its MS-ASL row; if that row is ever deleted,
        # 'ON DELETE SET NULL' just blanks the link instead of deleting the video's row too.
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS training_dataset (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            clip_id INTEGER,
            video_path TEXT UNIQUE,
            label TEXT NOT NULL,
            num_frames INTEGER,
            extracted_features_path TEXT,
            npy_path TEXT,
            split TEXT NOT NULL DEFAULT 'train',
            FOREIGN KEY (clip_id) REFERENCES video_clips(id) ON DELETE SET NULL
        );""")

        # Ensure schema compatibility if an older DB file was already present
        ensure_training_dataset_columns(cursor)

        # Database Index for Fast Partition Querying
        # Like the index of a book: finds 'all clips in the train split' without reading every row.
        cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_dataset_split ON training_dataset(split);
        """)

        # 3. Auto-seed gesture database directly from media_dataset subdirectories
        # One row per sign folder: 'thank_you' -> display name 'Thank You', and a minimum confidence of 45%
        # (the live app only shows that sign when the model is at least that sure). Existing rows are left alone.
        if os.path.exists(DATASET_DIR):
            valid_folders = [
                d for d in os.listdir(DATASET_DIR)
                if os.path.isdir(os.path.join(DATASET_DIR, d)) and not d.startswith('.')
            ]

            gestures_seed = [
                (folder, folder.replace('_', ' ').title(), 0.45)
                for folder in valid_folders
            ]

            cursor.executemany("""
                INSERT OR IGNORE INTO gesture_mappings (raw_label, display_name, min_score)
                VALUES (?, ?, ?);
            """, gestures_seed)

        # 4. Seed active non-manual facial expression markers (version-aware, preserves user edits)
        seed_expression_thresholds(cursor, force='--reset-expressions' in sys.argv)

        # Nothing is written to disk until commit(); 'finally' below always closes the database, even after an error.
        conn.commit()
    finally:
        conn.close()

    print("Database & dataset structures initialized successfully.")
    print(f"Place your ASL videos in subdirectories here: {DATASET_DIR}")


if __name__ == "__main__":
    init_system()