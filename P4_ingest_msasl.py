"""
P4_ingest_msasl.py -- copies the MS-ASL metadata (MSASL_train/val/test.json) into the database.

MS-ASL doesn't contain videos, only a list of YouTube links with the start/end time of each sign, who signs it,
the sign's name and which split (train/val/test) the clip belongs to. This script reads the three JSON files and
stores every entry in the video_clips table of saign_vision.db, where the other scripts can look clips up.

Safe to re-run: entries already in the table are skipped, never duplicated.
Run:  python P4_ingest_msasl.py   (then it prints how many clips are in each split)
"""
import json
import os
import sqlite3

# Define paths anchored to the script directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(SCRIPT_DIR, 'saign_vision.db')

# Define input split files
# The three MS-ASL files and the split each one represents. They must sit next to this script.
json_files = {
    'train': os.path.join(SCRIPT_DIR, 'MSASL_train.json'),
    'val': os.path.join(SCRIPT_DIR, 'MSASL_val.json'),
    'test': os.path.join(SCRIPT_DIR, 'MSASL_test.json')
}


def to_float(value):
    """Converts a value to a decimal number, or None if it's missing or not a number (instead of crashing)."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def to_int(value):
    """Converts a value to a whole number, or None if it's missing or not a number (instead of crashing)."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def normalize_box(raw_box):
    """Safely extracts 4 float bounding-box coordinates even if 'box' is null or malformed."""
    # 'box' should be a list of 4 numbers; pad short lists with None so we always return exactly 4 values.
    if isinstance(raw_box, (list, tuple)):
        padded = [to_float(v) for v in raw_box[:4]] + [None] * max(0, 4 - len(raw_box))
        return padded[0], padded[1], padded[2], padded[3]
    return None, None, None, None


def ingest_data():
    """Reads JSON files and populates the SQLite database table."""
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    try:
        cursor = conn.cursor()

        # Create target table if it doesn't exist
        cursor.execute('''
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
            )
        ''')

        # Only run one-time cleanup migration if the unique index does not exist yet
        # The unique index (created below) is what stops duplicate rows. If it doesn't exist yet, this is an
        # older database that may already contain duplicates, so clean those up first -- otherwise creating it fails.
        has_unique_idx = cursor.execute("""
            SELECT 1 FROM sqlite_master
            WHERE type = 'index' AND name = 'idx_video_clips_unique'
        """).fetchone() is not None

        if not has_unique_idx:
            # Remove duplicates: first trim stray spaces from URLs so identical links compare equal, then keep only
            # the first copy (lowest id) of each clip, where a 'clip' = same sign + URL + start + end + split.
            cursor.execute('''
                UPDATE video_clips
                SET url = TRIM(url)
                WHERE url IS NOT NULL AND url != TRIM(url)
            ''')
            cursor.execute('''
                DELETE FROM video_clips
                WHERE id NOT IN (
                    SELECT MIN(id)
                    FROM video_clips
                    GROUP BY
                        COALESCE(clean_text, ''),
                        COALESCE(TRIM(url), ''),
                        COALESCE(start_time, -1.0),
                        COALESCE(end_time, -1.0),
                        COALESCE(split, '')
                )
            ''')

        # COALESCE ensures NULL fields are still deduplicated properly in SQLite
        # (COALESCE swaps empty values for a fixed placeholder: SQLite treats every NULL as different,
        # so rows with missing fields would otherwise never count as duplicates.)
        cursor.execute('''
            CREATE UNIQUE INDEX IF NOT EXISTS idx_video_clips_unique
            ON video_clips (
                COALESCE(clean_text, ''),
                COALESCE(url, ''),
                COALESCE(start_time, -1.0),
                COALESCE(end_time, -1.0),
                COALESCE(split, '')
            )
        ''')

        # Read each JSON file; a missing or broken file is reported and skipped rather than stopping everything.
        for split_name, file_path in json_files.items():
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except FileNotFoundError:
                print(f"Warning: {file_path} not found. Skipping.")
                continue
            except (json.JSONDecodeError, OSError) as e:
                print(f"Warning: Failed to read {file_path} ({e}). Skipping.")
                continue

            if not isinstance(data, list):
                print(f"Warning: Expected a JSON list in {file_path}. Skipping.")
                continue

            records_to_insert = []
            for entry in data:
                if not isinstance(entry, dict):
                    continue

                # Tidy the values: strip stray spaces from the URL and sign name ('clean_text' is preferred over 'text').
                raw_url = entry.get('url')
                clean_url = raw_url.strip() if isinstance(raw_url, str) else raw_url

                raw_text = entry.get('clean_text') or entry.get('text')
                clean_text = raw_text.strip() if isinstance(raw_text, str) else raw_text

                b_ymin, b_xmin, b_ymax, b_xmax = normalize_box(entry.get('box'))
                # One tuple per clip, in the same order as the columns in the INSERT statement below.
                records_to_insert.append((
                    clean_text,
                    to_int(entry.get('label')),
                    to_int(entry.get('signer_id')),
                    to_int(entry.get('signer')),
                    to_float(entry.get('start_time')),
                    to_float(entry.get('end_time')),
                    to_int(entry.get('start')),
                    to_int(entry.get('end')),
                    clean_url,
                    entry.get('file'),
                    split_name,
                    b_ymin, b_xmin, b_ymax, b_xmax
                ))

            # total_changes counts every row SQLite has written; the difference before/after = rows actually added.
            changes_before = conn.total_changes
            cursor.executemany('''
                INSERT OR IGNORE INTO video_clips (
                    clean_text, label, signer_id, signer, start_time, end_time,
                    start_frame, end_frame, url, file_title, split,
                    box_ymin, box_xmin, box_ymax, box_xmax
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', records_to_insert)
            inserted_count = conn.total_changes - changes_before
            # ('OR IGNORE' in the INSERT above silently skips clips already in the table, thanks to the unique index.)

            print(f"Processed {len(records_to_insert)} items for split: {split_name} (new rows inserted: {inserted_count})")

        conn.commit()
    finally:
        conn.close()


def print_split_percentages():
    """Queries the database and displays the distribution of train/val/test splits."""
    if not os.path.exists(DB_PATH):
        print("Database file not found. Nothing to summarize.")
        return

    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    try:
        cursor = conn.cursor()
        # Clips per split and their share of all clips (NULLIF avoids a divide-by-zero error when the table is empty).
        query = '''
            SELECT
                split,
                COUNT(*) AS clip_count,
                ROUND(COUNT(*) * 100.0 / NULLIF((SELECT COUNT(*) FROM video_clips), 0), 2) AS percentage
            FROM video_clips
            GROUP BY split;
        '''
        results = cursor.execute(query).fetchall()
        print("\n--- Database Split Distribution ---")
        for split, count, pct in results:
            pct_display = f"{pct}%" if pct is not None else "0.0%"
            print(f"Split: {split:<6} | Clips: {count:<6} | Share: {pct_display}")
    except sqlite3.OperationalError as e:
        print(f"Error reading database: {e}")
    finally:
        conn.close()


# Runs only when this file is started directly (not when another script imports it).
if __name__ == '__main__':
    ingest_data()
    print_split_percentages()