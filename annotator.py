from flask import Flask, render_template, jsonify, request, Response
import os, csv, re, json, shutil, time, tempfile

app = Flask(__name__, template_folder='templates')

DATA_DIR = "/mnt/e/research/vflm_data"
DATASETS = ["EgoSchema", "ViCaS"]
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_JSON = os.path.join(SCRIPT_DIR, "annotations.json")
FIELDNAMES = ['video_path', 'c_range', 'motion_type', 'user_prompt', 'ground_truth', 'dataset']

# Append-only journal — never overwritten, never deleted. One JSON object per line.
# Even if annotations.json gets corrupted or wiped, this file has every save ever made.
JOURNAL_FILE = os.path.join(SCRIPT_DIR, "annotations.journal.jsonl")

# Keep this many rolling backups before destructive writes
MAX_BACKUPS = 5


# --- Safe I/O helpers --------------------------------------------------------

def sanitize_row(row):
    """Strip unknown keys (e.g. None from Excel corruption) and keep only FIELDNAMES."""
    return {k: str(row.get(k, '')).strip() for k in FIELDNAMES}


def load_annotations_list():
    """Load annotations as a flat list of dicts. Returns [] if file missing or corrupt."""
    if not os.path.exists(OUTPUT_JSON):
        return []
    try:
        with open(OUTPUT_JSON, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, list):
            return [sanitize_row(row) for row in data if isinstance(row, dict)]
        return []
    except (json.JSONDecodeError, OSError) as e:
        print(f"WARNING: Failed to load {OUTPUT_JSON}: {e}")
        return []


def load_annotations():
    """Load annotations grouped by video_path."""
    rows = load_annotations_list()
    result = {}
    for row in rows:
        p = row.get('video_path', '')
        result.setdefault(p, []).append(row)
    return result


def atomic_write_json(filepath, data):
    """Write JSON to a temp file, then atomically replace the target.
    If anything fails, the original file is untouched."""
    dir_name = os.path.dirname(filepath)
    fd, tmp_path = tempfile.mkstemp(suffix='.tmp', dir=dir_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, filepath)
    except Exception:
        # Clean up temp file on failure
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def rotate_backups(filepath):
    """Keep rolling backups: .bak.1 (newest) through .bak.{MAX_BACKUPS} (oldest).
    Only runs if the file exists and has content."""
    if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
        return

    # Shift existing backups: .bak.4 -> .bak.5, .bak.3 -> .bak.4, etc.
    for i in range(MAX_BACKUPS, 1, -1):
        src = f"{filepath}.bak.{i - 1}"
        dst = f"{filepath}.bak.{i}"
        if os.path.exists(src):
            shutil.move(src, dst)

    # Current file becomes .bak.1
    shutil.copy2(filepath, f"{filepath}.bak.1")


def journal_append(action, data):
    """Append a line to the append-only journal. Never overwrites."""
    entry = {
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'action': action,
        'data': data,
    }
    try:
        with open(JOURNAL_FILE, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    except OSError as e:
        print(f"WARNING: Failed to write journal: {e}")


def save_annotations_list(rows, backup=True):
    """Safely write the full annotations list with backup and verification."""
    if backup:
        rotate_backups(OUTPUT_JSON)

    atomic_write_json(OUTPUT_JSON, rows)

    # Verify: re-read and check row count
    verify = load_annotations_list()
    if len(verify) != len(rows):
        print(f"WARNING: Write verification failed! Wrote {len(rows)}, read back {len(verify)}")


# --- Migration helper --------------------------------------------------------

def migrate_csv_to_json():
    """One-time migration: if annotations.csv exists but annotations.json doesn't,
    convert CSV to JSON."""
    csv_path = os.path.join(SCRIPT_DIR, "annotations.csv")
    if os.path.exists(csv_path) and not os.path.exists(OUTPUT_JSON):
        print(f"Migrating {csv_path} -> {OUTPUT_JSON}")
        rows = []
        try:
            with open(csv_path, 'r', encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    rows.append(sanitize_row(row))
            atomic_write_json(OUTPUT_JSON, rows)
            print(f"  Migrated {len(rows)} annotations")
        except Exception as e:
            print(f"  Migration failed: {e}")


# --- Routes ------------------------------------------------------------------

def get_videos():
    videos = []
    for dataset in DATASETS:
        d = os.path.join(DATA_DIR, dataset)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm')):
                videos.append({"path": os.path.join(d, f), "dataset": dataset, "filename": f})
    return videos


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/videos')
def api_videos():
    videos = get_videos()
    ann = load_annotations()
    for v in videos:
        v['clip_count'] = len(ann.get(v['path'], []))
    return jsonify(videos)


@app.route('/api/video')
def serve_video():
    path = request.args.get('path', '')
    try:
        if not os.path.realpath(path).startswith(os.path.realpath(DATA_DIR)):
            return "Forbidden", 403
    except Exception:
        return "Bad Request", 400
    if not os.path.isfile(path):
        return "Not Found", 404

    size = os.path.getsize(path)
    rng = request.headers.get('Range')

    if rng:
        m = re.search(r'bytes=(\d+)-(\d*)', rng)
        start = int(m.group(1)) if m else 0
        end = int(m.group(2)) if m and m.group(2) else size - 1
        length = end - start + 1

        def gen():
            with open(path, 'rb') as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    yield chunk

        resp = Response(gen(), 206, mimetype='video/mp4')
        resp.headers['Content-Range'] = f'bytes {start}-{end}/{size}'
        resp.headers['Accept-Ranges'] = 'bytes'
        resp.headers['Content-Length'] = str(length)
        return resp

    def gen_full():
        with open(path, 'rb') as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                yield chunk

    resp = Response(gen_full(), 200, mimetype='video/mp4')
    resp.headers['Accept-Ranges'] = 'bytes'
    resp.headers['Content-Length'] = str(size)
    return resp


@app.route('/api/save', methods=['POST'])
def save():
    data = request.json
    row = sanitize_row(data)
    missing = [f for f in FIELDNAMES if not row[f]]
    if missing:
        return jsonify({"error": f"Missing: {missing}"}), 400

    # 1. Journal first (append-only, survives any crash below)
    journal_append('save', row)

    # 2. Load, append, save with backup
    rows = load_annotations_list()
    rows.append(row)
    save_annotations_list(rows, backup=False)  # no backup needed for appends

    return jsonify({"status": "ok"})


@app.route('/api/annotations')
def get_ann():
    vp = request.args.get('video_path', '')
    ann = load_annotations()
    return jsonify(ann.get(vp, []) if vp else ann)


@app.route('/api/delete_last', methods=['POST'])
def delete_last():
    vp = request.json.get('video_path', '')
    rows = load_annotations_list()
    if not rows:
        return jsonify({"error": "No annotations"}), 404

    idx = next((i for i in range(len(rows) - 1, -1, -1) if rows[i].get('video_path') == vp), None)
    if idx is None:
        return jsonify({"error": "No annotation for this video"}), 404

    deleted = rows.pop(idx)

    # 1. Journal the deletion (append-only record)
    journal_append('delete', deleted)

    # 2. Backup then atomic write (this is destructive, so backup first)
    save_annotations_list(rows, backup=True)

    return jsonify({"status": "ok"})


if __name__ == '__main__':
    migrate_csv_to_json()
    print(f"VFLM Annotator -> http://localhost:5555")
    print(f"Data:    {DATA_DIR}")
    print(f"Output:  {OUTPUT_JSON}")
    print(f"Journal: {JOURNAL_FILE}")
    print(f"Backups: {OUTPUT_JSON}.bak.1 ... .bak.{MAX_BACKUPS}")
    app.run(debug=False, port=5555, threaded=True)