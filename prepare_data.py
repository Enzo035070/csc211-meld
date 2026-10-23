"""Verify, extract and index the MELD_audio dataset.

Usage:  python prepare_data.py

Expects the six files fetched by download_data.py in data/raw/. Produces
  data/audio/{train,dev,test}/dia{D}_utt{U}.flac
  data/manifest.csv    one row per clip that has both a label and audio
and prints a summary. Standard library only; safe to re-run.
"""
import csv
import hashlib
import shutil
import sys
import tarfile
from collections import Counter
from pathlib import Path

from download_data import FILES, RAW_DIR

DATA_DIR = RAW_DIR.parent
SPLITS = ["train", "dev", "test"]  # dev is the validation split
# label ids follow the order on the dataset card
EMOTIONS = ["neutral", "joy", "sadness", "anger", "fear", "disgust", "surprise"]
MANIFEST_COLUMNS = [
    "split", "clip_id", "path", "emotion", "label", "sentiment", "speaker",
    "dialogue_id", "utterance_id", "duration_s", "text"
]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def check_raw(raw_dir, files):
    """Stop early if a download is missing or truncated."""
    problems = []
    for remote, (size, _) in files.items():
        path = raw_dir / Path(remote).name
        if not path.exists():
            problems.append(f"missing: {path}")
        elif path.stat().st_size != size:
            problems.append(f"wrong size: {path} is {path.stat().st_size:,} bytes, "
                            f"expected {size:,}")
    if problems:
        sys.exit("Raw files are not ready:\n  " + "\n  ".join(problems) +
                 "\nRun download_data.py.")


def extract(data_dir, split, files):
    """Unpack one archive into data/audio/<split>/, once."""
    archive = data_dir / "raw" / f"{split}.tar.gz"
    out_dir = data_dir / "audio" / split
    done_marker = out_dir / ".extracted"
    if done_marker.exists():
        return
    print(f"{split}: checking archive ...", flush=True)
    expected = files[f"archive/{split}.tar.gz"][1]
    if expected and sha256(archive) != expected:
        sys.exit(f"{archive} is corrupted (checksum mismatch). "
                 "Delete it and run download_data.py.")
    print(f"{split}: extracting ...", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        for member in tar:
            name = Path(member.name).name
            if (not member.isfile() or not name.endswith(".flac")
                    or name.startswith("._")):
                continue
            # written by basename so nothing in the archive can land outside out_dir
            with tar.extractfile(member) as src, open(out_dir / name, "wb") as dst:
                shutil.copyfileobj(src, dst)
    done_marker.touch()


def flac_info(path):
    """Return (sample_rate, channels, total_samples) from the FLAC STREAMINFO header."""
    with open(path, "rb") as f:
        head = f.read(42)
    if len(head) < 42 or head[:4] != b"fLaC" or head[4] & 0x7F != 0:
        raise ValueError(f"not a FLAC file: {path}")
    # bytes 18 to 25 pack the sample rate and channels and bit depth and sample count
    packed = int.from_bytes(head[18:26], "big")
    return packed >> 44, ((packed >> 41) & 0x7) + 1, packed & ((1 << 36) - 1)


def fix_text(text):
    # the CSVs carry cp1252 punctuation as raw C1 control characters so map them back
    fixed = "".join(
        c.encode("latin-1").decode("cp1252", "replace") if "\x80" <= c <= "\x9f" else c
        for c in text)
    return fixed.replace("\xa0", " ").strip()


def index_split(data_dir, split):
    """Match CSV rows to extracted audio.
    Returns (csv_rows, rows, no_audio, no_label, odd_format)."""
    audio_dir = data_dir / "audio" / split
    unclaimed = {p.stem for p in audio_dir.glob("*.flac")}
    csv_rows, rows, no_audio, odd_format = 0, [], [], []
    with open(data_dir / "raw" / f"{split}.csv", newline="", encoding="utf-8-sig") as f:
        for record in csv.DictReader(f):
            csv_rows += 1
            clip_id = f"dia{record['Dialogue_ID']}_utt{record['Utterance_ID']}"
            if clip_id not in unclaimed:
                no_audio.append(clip_id)
                continue
            unclaimed.discard(clip_id)
            try:
                sample_rate, channels, samples = flac_info(
                    audio_dir / f"{clip_id}.flac")
            except ValueError:
                odd_format.append(f"{clip_id} (unreadable)")
                continue
            if sample_rate != 16000 or channels != 1:
                odd_format.append(f"{clip_id} ({sample_rate} Hz, {channels} ch)")
            rows.append({
                "split": split,
                "clip_id": clip_id,
                "path": f"audio/{split}/{clip_id}.flac",
                "emotion": record["Emotion"],
                "label": EMOTIONS.index(record["Emotion"]),
                "sentiment": record["Sentiment"],
                "speaker": record["Speaker"],
                "dialogue_id": record["Dialogue_ID"],
                "utterance_id": record["Utterance_ID"],
                "duration_s": round(samples / sample_rate, 3),
                "text": fix_text(record["Utterance"]),
            })
    return csv_rows, rows, no_audio, sorted(unclaimed), odd_format


def show(label, items, limit=8):
    if items:
        more = f" ... +{len(items) - limit} more" if len(items) > limit else ""
        print(f"  {label} ({len(items)}): {', '.join(items[:limit])}{more}")


def report(by_split):
    print("\nEmotion counts")
    print(" " * 10 + "".join(f"{s:>15}" for s in SPLITS))
    counts = {s: Counter(r["emotion"] for r in rows) for s, rows in by_split.items()}
    for emotion in EMOTIONS:
        cells = "".join(
            f"{counts[s][emotion]:>8} "
            f"{100 * counts[s][emotion] / max(len(by_split[s]), 1):5.1f}%"
            for s in SPLITS)
        print(f"{emotion:<10}{cells}")
    print(f"{'total':<10}" + "".join(f"{len(by_split[s]):>8}       " for s in SPLITS))

    print("\nClip length in seconds")
    print(f"{'':<8}{'hours':>7}{'median':>8}{'p95':>7}"
          f"{'max':>8}{'<0.5s':>7}{'>15s':>6}")
    for split in SPLITS:
        d = sorted(r["duration_s"] for r in by_split[split])
        if not d:
            continue
        print(f"{split:<8}{sum(d) / 3600:>7.2f}{d[len(d) // 2]:>8.2f}"
              f"{d[int(len(d) * 0.95)]:>7.2f}{d[-1]:>8.1f}"
              f"{sum(x < 0.5 for x in d):>7}{sum(x > 15 for x in d):>6}")

    everything = [r for rows in by_split.values() for r in rows]
    longest = sorted(everything, key=lambda r: -r["duration_s"])[:5]
    print("\nLongest clips: " +
          ", ".join(f"{r['split']}/{r['clip_id']} {r['duration_s']:.1f}s"
                    for r in longest))


def main(data_dir=DATA_DIR, files=FILES):
    check_raw(data_dir / "raw", files)
    by_split = {}
    for split in SPLITS:
        extract(data_dir, split, files)
        csv_rows, rows, no_audio, no_label, odd_format = index_split(data_dir, split)
        by_split[split] = rows
        print(f"{split}: {csv_rows} csv rows, {len(rows)} usable clips")
        show("labelled but no audio", no_audio)
        show("audio but no label", no_label)
        show("unexpected format", odd_format)

    manifest = data_dir / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for split in SPLITS:
            writer.writerows(by_split[split])
    report(by_split)
    print(f"\nWrote {manifest}")


if __name__ == "__main__":
    main()
