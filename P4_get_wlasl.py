"""
P4_get_wlasl.py -- adds WLASL (https://github.com/dxli94/WLASL) clips as EXTRA TRAINING DATA.

Why a separate script: MS-ASL stays the source of truth for validation and test. Every WLASL clip downloaded
here is saved as <sign>_<n>_train.mp4, so it can only ever be used for training -- MS-ASL's val/test splits are
never touched or enlarged.

WLASL and MS-ASL were both partly built from the same YouTube videos, so before anything is downloaded each
WLASL clip is checked against the MS-ASL JSON files:
  1. EXCLUDED if it comes from a YouTube video that MS-ASL uses for ANY val or test clip. Same video means the
     same signer (and possibly the very same clip): training on it would leak into validation/test.
  2. EXCLUDED if it overlaps an MS-ASL train clip from the same YouTube video by OVERLAP_FRACTION or more
     (a duplicate: you'd just have the same clip twice).
  3. Duplicates inside WLASL itself are only downloaded once.
Clips from non-YouTube sites (signingsavvy, handspeak, aslpro, ...) can't be in MS-ASL, which is YouTube-only.
Every decision is written to wlasl_overlap_report.csv so you can check (or cite) exactly what was excluded.

Usage (same cookie options as P4_get_msasl.py, whose download code this reuses):
    python P4_get_wlasl.py --report-only      # just check overlaps and write the report, download nothing
    python P4_get_wlasl.py                    # download clips for the signs already in media_dataset/
    python P4_get_wlasl.py --scope msasl      # ...for every sign MS-ASL also has
Then run P4_train_model.py as usual: the new clips are extracted and added to training automatically.

WLASL is released under the Computational Use of Data Agreement (C-UDA): fine for research/education, see the
licence file in the WLASL repository.
"""
import argparse
import csv
import json
import os
import random
import sys
import time
import urllib.request
from collections import Counter, defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import P4_get_msasl as msasl  # noqa: E402  (download, cookies, naming and manifest helpers are shared)

# ==============================================================================
# CONFIGURATION
# ==============================================================================
WLASL_JSON_PATH = os.path.join(SCRIPT_DIR, 'WLASL_v0.3.json')
WLASL_JSON_URL = 'https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json'
MANIFEST_PATH = os.path.join(msasl.MEDIA_DATASET_DIR, '.wlasl_download_manifest.json')
REPORT_PATH = os.path.join(SCRIPT_DIR, 'wlasl_overlap_report.csv')

# Which signs to download WLASL clips for:
#   'local' = only signs that already have a folder in media_dataset/ (the ones you're training) -- default
#   'msasl' = every sign MS-ASL also has (so each new sign still has MS-ASL validation/test clips)
#   'all'   = every WLASL sign (signs MS-ASL lacks would have NO validation data -- not recommended)
SIGN_SCOPE = 'local'
MAX_NEW_PER_SIGN = None          # cap on WLASL clips added per sign (None = all that pass the checks)
BATCH_SIZE_CLASSES = 20          # signs processed per run, like P4_get_msasl.py
OVERLAP_FRACTION = 0.5           # overlap (of the shorter clip) that makes a WLASL clip a duplicate
MAX_CLIP_SECONDS = 15.0          # WLASL "whole video" entries (frame_end = -1) are cut to this length
NON_YOUTUBE_DELAY_SEC = (1.0, 2.5)  # politeness delay for dictionary sites (YouTube uses P4_get_msasl's 5-10 s)

# Failures on dictionary sites that mean the file is gone (WLASL is from 2020; many links have died since)
DEAD_LINK_MARKERS = ("http error 404", "http error 410", "http error 403", "unable to download webpage",
                     "name or service not known", "nodename nor servname", "getaddrinfo failed",
                     "unsupported url", "no video formats found", "certificate verify failed")

KEEP, EXCLUDED_VALTEST, EXCLUDED_DUP_TRAIN, EXCLUDED_DUP_WLASL, EXCLUDED_SCOPE, EXCLUDED_BAD = (
    "keep", "excluded: same YouTube video as an MS-ASL val/test clip",
    "excluded: duplicate of an MS-ASL train clip", "excluded: duplicate inside WLASL",
    "skipped: sign outside SIGN_SCOPE", "skipped: missing/invalid URL or times")


# ==============================================================================
# LOADING
# ==============================================================================
def load_wlasl():
    """Loads WLASL_v0.3.json, downloading it from the WLASL GitHub repository the first time."""
    if not os.path.exists(WLASL_JSON_PATH):
        print(f"[INFO] {os.path.basename(WLASL_JSON_PATH)} not found; downloading it from the WLASL repository...")
        try:
            tmp = WLASL_JSON_PATH + '.tmp'
            urllib.request.urlretrieve(WLASL_JSON_URL, tmp)
            os.replace(tmp, WLASL_JSON_PATH)
        except Exception as e:
            raise SystemExit(f"[ERROR] Could not download {WLASL_JSON_URL} ({e}). Download WLASL_v0.3.json from "
                             f"the 'start_kit' folder of https://github.com/dxli94/WLASL and put it next to this script.")
    with open(WLASL_JSON_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise SystemExit(f"[ERROR] Unexpected format in {WLASL_JSON_PATH}.")
    return data


def load_msasl_index():
    """
    From the MS-ASL JSON files: YouTube IDs used by val/test, the train clips' time ranges per YouTube ID, and
    the set of MS-ASL sign names. Refuses to run without all three files: the overlap check depends on them.
    """
    valtest_videos, train_segments, signs = set(), defaultdict(list), set()
    for path in msasl.JSON_FILES:
        if not os.path.exists(path):
            raise SystemExit(f"[ERROR] {path} is missing. The MS-ASL train/val/test JSON files are needed to "
                             "check WLASL for overlaps; put them next to this script.")
        name = os.path.basename(path).lower()
        split = 'test' if 'test' in name else 'val' if 'val' in name else 'train'
        with open(path, 'r', encoding='utf-8') as f:
            entries = json.load(f)
        for entry in entries if isinstance(entries, list) else []:
            if not isinstance(entry, dict):
                continue
            signs.add(msasl.sanitize_label(entry.get('clean_text') or entry.get('text')))
            yt_id = msasl.get_youtube_id((entry.get('url') or '').strip())
            if not yt_id:
                continue
            if split == 'train':
                start = msasl.parse_timestamp(entry.get('start_time'), 0.0) or 0.0
                end = msasl.parse_timestamp(entry.get('end_time'), 0.0) or 0.0
                train_segments[yt_id].append((start, end))
            else:
                valtest_videos.add(yt_id)
    return valtest_videos, train_segments, signs


# ==============================================================================
# OVERLAP CHECK
# ==============================================================================
def clip_times(instance):
    """(start, end) seconds of a WLASL instance. frame_start is 1-based; frame_end = -1 means 'to the end'."""
    fps = float(instance.get('fps') or 25) or 25.0
    start = max(0.0, (int(instance.get('frame_start') or 1) - 1) / fps)
    frame_end = int(instance.get('frame_end') or -1)
    end = frame_end / fps if frame_end > 0 else start + MAX_CLIP_SECONDS
    return start, min(end, start + MAX_CLIP_SECONDS)


def overlaps(a_start, a_end, b_start, b_end, fraction=OVERLAP_FRACTION):
    shorter = min(a_end - a_start, b_end - b_start)
    inter = min(a_end, b_end) - max(a_start, b_start)
    return shorter > 0 and inter >= fraction * shorter


def classify_instances(wlasl, valtest_videos, train_segments, msasl_signs, local_signs, scope, only_signs=None):
    """Returns a list of dicts (one per WLASL instance) with the decision and the data needed to download it."""
    decisions, seen = [], set()
    for gloss_entry in wlasl:
        sign = msasl.sanitize_label(gloss_entry.get('gloss'))
        for inst in gloss_entry.get('instances') or []:
            url = (inst.get('url') or '').strip()
            row = {'sign': sign, 'video_id': str(inst.get('video_id')), 'url': url,
                   'source': inst.get('source', ''), 'wlasl_split': inst.get('split', '')}
            try:
                row['start'], row['end'] = clip_times(inst)
            except (TypeError, ValueError):
                row['start'], row['end'] = 0.0, 0.0
            yt_id = msasl.get_youtube_id(url) if ('youtube' in url or 'youtu.be' in url) else None
            row['youtube_id'] = yt_id or ''

            if only_signs and sign not in only_signs:
                row['decision'] = EXCLUDED_SCOPE
            elif not only_signs and ((scope == 'local' and sign not in local_signs) or
                                     (scope == 'msasl' and sign not in msasl_signs)):
                row['decision'] = EXCLUDED_SCOPE
            elif not url or row['end'] <= row['start']:
                row['decision'] = EXCLUDED_BAD
            elif yt_id and yt_id in valtest_videos:
                row['decision'] = EXCLUDED_VALTEST
            elif yt_id and any(overlaps(row['start'], row['end'], a, b) for a, b in train_segments.get(yt_id, ())):
                row['decision'] = EXCLUDED_DUP_TRAIN
            else:
                key = (yt_id or url, round(row['start'], 1), round(row['end'], 1))
                row['decision'] = EXCLUDED_DUP_WLASL if key in seen else KEEP
                seen.add(key)
            decisions.append(row)
    return decisions


def write_report(decisions):
    fields = ['decision', 'sign', 'video_id', 'source', 'wlasl_split', 'youtube_id', 'start', 'end', 'url']
    with open(REPORT_PATH, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in decisions:
            if row['decision'] != EXCLUDED_SCOPE:
                writer.writerow(dict(row, start=f"{row['start']:.2f}", end=f"{row['end']:.2f}"))


def print_summary(decisions):
    in_scope = [d for d in decisions if d['decision'] != EXCLUDED_SCOPE]
    counts = Counter(d['decision'] for d in in_scope)
    print(f"\n--- WLASL overlap check ({len(in_scope)} clips for the selected signs) ---")
    for decision in (KEEP, EXCLUDED_VALTEST, EXCLUDED_DUP_TRAIN, EXCLUDED_DUP_WLASL, EXCLUDED_BAD):
        print(f"  {counts.get(decision, 0):6d}  {decision}")
    per_sign = Counter(d['sign'] for d in in_scope if d['decision'] == KEEP)
    if per_sign:
        print("Usable WLASL clips per sign: " + ", ".join(f"{s} {n}" for s, n in sorted(per_sign.items())))
    print(f"Full list with reasons: {REPORT_PATH}")


# ==============================================================================
# MANIFEST (own file, same format as P4_get_msasl.py's)
# ==============================================================================
def load_manifest():
    if not os.path.exists(MANIFEST_PATH):
        return {}
    try:
        with open(MANIFEST_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        os.replace(MANIFEST_PATH, MANIFEST_PATH + '.corrupt')
        print(f"[WARN] {MANIFEST_PATH} was unreadable; moved aside and starting fresh.")
        return {}


def save_manifest(manifest):
    msasl._atomic_write_json(MANIFEST_PATH, manifest)


def is_dead_link(stderr_text):
    text = (stderr_text or '').lower()
    return any(marker in text for marker in DEAD_LINK_MARKERS)


# ==============================================================================
# DOWNLOADING
# ==============================================================================
def download_wlasl(decisions, max_per_sign=MAX_NEW_PER_SIGN, skip_preflight=False):
    ytdlp_cmd = msasl.resolve_ytdlp_command()
    if ytdlp_cmd is None or not msasl.shutil.which("ffmpeg"):
        raise RuntimeError("Both 'yt-dlp' and 'ffmpeg' must be installed and on your PATH (see P4_get_msasl.py).")

    manifest = load_manifest()
    existing_folders = msasl.get_existing_folders()
    by_sign = defaultdict(list)
    for row in decisions:
        if row['decision'] == KEEP:
            folder = existing_folders.get(row['sign'], row['sign'])
            key = f"wlasl_{row['video_id']}"
            if not msasl.is_clip_handled(folder, os.path.join(msasl.MEDIA_DATASET_DIR, folder), (key,), manifest):
                by_sign[folder].append((row, key))

    if max_per_sign:
        for folder in list(by_sign):
            done = sum(1 for v in (manifest.get(folder) or {}).values() if msasl.is_downloaded_status(v))
            by_sign[folder] = by_sign[folder][:max(0, max_per_sign - done)]
    by_sign = {k: v for k, v in by_sign.items() if v}
    if not by_sign:
        print("\nNothing left to download: every usable WLASL clip for these signs is already handled.")
        return

    # Signs with the fewest clips on disk first: they gain the most
    order = sorted(by_sign, key=lambda f: (msasl.count_local_videos(os.path.join(msasl.MEDIA_DATASET_DIR, f)), f))
    batch = order[:BATCH_SIZE_CLASSES]

    have_cookies = bool(msasl.get_cookie_args())
    needs_youtube = any(row['youtube_id'] for f in batch for row, _ in by_sign[f])
    if needs_youtube:
        print(f"YouTube cookies: {msasl.describe_cookie_source()}")
        if not skip_preflight and not msasl.run_preflight(ytdlp_cmd):
            print("\nStopping before any download: fix the YouTube problem above, then re-run.")
            return

    print(f"\n--- Downloading WLASL clips for {len(batch)} sign(s) ({len(order) - len(batch)} more in later runs) ---")
    streak, last_was_youtube, stop = [], None, False
    for c_idx, folder in enumerate(batch, 1):
        label_dir = os.path.join(msasl.MEDIA_DATASET_DIR, folder)
        os.makedirs(label_dir, exist_ok=True)
        manifest.setdefault(folder, {})
        next_num = msasl.get_next_video_number(label_dir, folder)
        ok = dead = retry = 0
        print(f"[{c_idx}/{len(batch)}] '{folder}': {len(by_sign[folder])} WLASL clip(s) to try "
              f"({msasl.count_local_videos(label_dir)} on disk)")

        for row, key in by_sign[folder]:
            if last_was_youtube is not None:
                delay = msasl.DOWNLOAD_DELAY_RANGE_SEC if last_was_youtube else NON_YOUTUBE_DELAY_SEC
                if delay[1] > 0:
                    time.sleep(random.uniform(*delay))
            file_name = f"{folder}_{next_num}_train.mp4"   # ALWAYS train: WLASL never enters val/test
            status, detail, stderr_text = msasl.download_clip(
                ytdlp_cmd, row['url'], row['start'], row['end'], os.path.join(label_dir, file_name))
            last_was_youtube = bool(row['youtube_id'])
            if status == msasl.DL_TRANSIENT and not row['youtube_id'] and is_dead_link(stderr_text + detail):
                status = msasl.DL_PERMANENT

            if status == msasl.DL_OK:
                manifest[folder][key] = file_name
                next_num += 1
                ok += 1
                streak.clear()
            elif status == msasl.DL_PERMANENT:
                manifest[folder][key] = msasl.FAILED_MARKER
                dead += 1
                streak.clear()
            elif status == msasl.DL_TRANSIENT:
                previous = manifest[folder].get(key)
                manifest[folder][key] = f"{msasl.RETRY_PREFIX}{msasl.transient_attempts(previous) + 1}"
                retry += 1
                streak.append((folder, key, previous))
                if len(streak) >= msasl.MAX_CONSECUTIVE_TRANSIENT:
                    for f_name, c_key, prev in streak:  # systemic problem: don't burn the clips' retry budgets
                        if prev is None:
                            manifest[f_name].pop(c_key, None)
                        else:
                            manifest[f_name][c_key] = prev
                    print(f"\n[STOP] {msasl.MAX_CONSECUTIVE_TRANSIENT} downloads in a row failed temporarily "
                          f"(last: {detail}). Check your connection and re-run.")
                    stop = True
            else:  # DL_BLOCKED (YouTube sign-in / throttling)
                print(f"\n[STOP] YouTube is blocking requests or the cookies are not usable ({detail}).")
                for hint in msasl.diagnose_failure(stderr_text, have_cookies):
                    print(f"  -> {hint}")
                stop = True
            save_manifest(manifest)
            if stop:
                break

        print(f"   -> {ok} downloaded, {dead} unavailable (dead link / removed video), {retry} will retry. "
              f"Now {msasl.count_local_videos(label_dir)} clip(s) in the folder.")
        if stop:
            break

    save_manifest(manifest)
    remaining = len(order) - len(batch)
    if not stop:
        print(f"\nBatch done.{f' Run again for the next {min(remaining, BATCH_SIZE_CLASSES)} sign(s).' if remaining else ''}")
    print("Next: run P4_train_model.py -- the new *_train.mp4 clips are extracted and added to training automatically.")


# ==============================================================================
# ENTRY POINT
# ==============================================================================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Add WLASL clips as extra TRAINING data, without overlapping "
                                                 "MS-ASL validation/test.")
    parser.add_argument("--report-only", action="store_true", help="check overlaps and write the report only")
    parser.add_argument("--scope", choices=("local", "msasl", "all"), default=SIGN_SCOPE,
                        help="which signs to fetch (default: %(default)s)")
    parser.add_argument("--signs", help="comma-separated sign names to fetch (overrides --scope)")
    parser.add_argument("--max-per-sign", type=int, default=MAX_NEW_PER_SIGN, help="cap on WLASL clips per sign")
    parser.add_argument("--browser", metavar="NAME[:PROFILE]", help="read YouTube cookies from this browser")
    parser.add_argument("--cookies-file", metavar="PATH", help="use this Netscape cookies.txt file")
    parser.add_argument("--no-cookies", action="store_true", help="do not send any cookies")
    parser.add_argument("--skip-preflight", action="store_true", help="skip the YouTube pre-flight check")
    parser.add_argument("--retry-failed", action="store_true", help="re-attempt clips recorded as unavailable")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    msasl.apply_cli_overrides(args)

    wlasl = load_wlasl()
    valtest_videos, train_segments, msasl_signs = load_msasl_index()
    local_signs = set(msasl.get_existing_folders())
    only_signs = {msasl.sanitize_label(s) for s in args.signs.split(',')} if args.signs else None
    if args.scope == 'local' and not local_signs and not only_signs:
        print("[WARN] media_dataset/ has no sign folders yet; use --scope msasl or --signs to choose signs.")
    if args.scope == 'all' and not only_signs:
        print("[WARN] --scope all includes signs MS-ASL doesn't have; those will have no validation/test clips.")

    decisions = classify_instances(wlasl, valtest_videos, train_segments, msasl_signs, local_signs,
                                   args.scope, only_signs)
    write_report(decisions)
    print_summary(decisions)
    if not args.report_only:
        download_wlasl(decisions, max_per_sign=args.max_per_sign, skip_preflight=args.skip_preflight)


if __name__ == "__main__":
    main()