"""Build the complete usable word animation vocabulary from both local datasets.

Keeps the curated original tracks, separates numbered image takes, and records
source paths and exclusions. Does not cut unaligned words out of sentence clips.
"""

import argparse
import json
import re
from collections import defaultdict

import cv2
import mediapipe as mp
import numpy as np

from scripts.build_isl_motion_bank import TAKES, extract_take, extract_images, frame_number
from signbridge.paths import AMRITA_CLIPS_DIR, ISL_WORD_FRAMES_DIR, ISL_MOTION_BANK_PATH, PROJECT_ROOT
from signbridge.speech.text import clean_text


AMRITA_NAMES = {
    "goodmorning": "good morning", "youareperfect": "you are perfect",
    "thankyou": "thank you", "tommorow": "tomorrow", "umberlla": "umbrella",
}
AMRITA_ALIASES = {
    "youareperfect": ["you are perfect"], "goodmorning": ["good morning"],
    "thankyou": ["thank you"], "tommorow": ["tommorow", "tomorrow"],
    "umberlla": ["umberlla", "umbrella"],
}
FOLDER_NAMES = {
    "COLLEGE_SCHOOL": ["college", "school"], "LIKE_LOVE": ["love", "like"],
    "HELLO_HI": ["hello", "hi"], "OLD_AGE": ["old age"],
    "SOME HOW": ["somehow"], "SOME ONE": ["someone"],
}


def relative(path):
    return path.relative_to(PROJECT_ROOT).as_posix()


def video_images(path):
    capture = cv2.VideoCapture(str(path))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS) or 25
        duration = count / fps
        for index in np.linspace(0, max(0, count - 1), max(2, min(72, round(duration * 12)))).astype(int):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if ok:
                yield frame
    finally:
        capture.release()


def image_takes(folder):
    groups = defaultdict(list)
    for path in sorted(folder.glob("*.jpg")):
        # E.g. FOOD (1) and FOOD-1 are different takes, never concatenate them.
        match = re.fullmatch(r"(.+?)\s*\((\d+)\)", path.stem)
        if match:
            key = match[1].strip().upper() + " parentheses"
        else:
            match = re.fullmatch(r"(.+?)-(\d+)", path.stem)
            key = match[1].strip().upper() + " dash" if match else path.stem.upper()
        if folder.name == "ROOM" and not path.stem.upper().startswith("ROOM"):
            continue  # This folder also contains mislabeled GO frames.
        groups[key].append(path)
    # Unnumbered first images belong with their numbered series (PLEASE.jpg,
    # PLEASE-1.jpg). Avoid leaving a genuine two-frame sign unavailable.
    for key in list(groups):
        if not key.endswith((" parentheses", " dash")):
            target = next((key + suffix for suffix in (" dash", " parentheses") if key + suffix in groups), None)
            if target:
                groups[target].extend(groups.pop(key))
    return sorted((sorted(paths, key=frame_number) for paths in groups.values() if len(paths) >= 2),
                  key=lambda paths: (-len(paths), paths[0].name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Re-extract tracks instead of using the packaged cache.")
    args = parser.parse_args()
    manifest_path = ISL_MOTION_BANK_PATH.with_name("word_vocabulary.json")
    cached = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() and not args.rebuild else {}
    bank = {}
    if ISL_MOTION_BANK_PATH.exists():
        with np.load(ISL_MOTION_BANK_PATH, allow_pickle=False) as saved:
            bank = {key: saved[key] for key in saved.files if cached or key in TAKES}
    words = {key.lower(): key for key in TAKES}
    words["hi"] = "HELLO"
    words.update(cached.get("words", {}))
    sources = {key: {"dataset": "ISL-CSLRT", "folder": folder, "pattern": pattern, "curated": True}
               for key, (folder, pattern) in TAKES.items()}
    sources.update(cached.get("tracks", {}))
    excluded = []
    coverage = {}
    with mp.solutions.holistic.Holistic(static_image_mode=True, model_complexity=1,
                                       min_detection_confidence=0.45) as model:
        for gloss, (folder, pattern) in TAKES.items():
            if gloss not in bank:
                bank[gloss] = extract_take(model, folder, pattern)
        for folder in sorted(ISL_WORD_FRAMES_DIR.iterdir()):
            if not folder.is_dir():
                continue
            if folder.name == "I_ME_MINE_MY":
                # MY has its own take; do not reuse the I/ME pointing motion.
                try:
                    if "MY" not in bank:
                        bank["MY"] = extract_take(model, folder.name, r"MY-\d+\.jpg")
                    words.update(my="MY", mine="MY")
                    sources["MY"] = {"dataset": "ISL-CSLRT", "folder": folder.name, "pattern": r"MY-\d+\.jpg"}
                    coverage[relative(folder)] = "I, ME, MY"
                except ValueError as error:
                    excluded.append({"source": relative(folder), "reason": str(error)})
                continue
            aliases = FOLDER_NAMES.get(folder.name, [folder.name.lower()])
            aliases = [clean_text(alias) for alias in aliases]
            existing = words.get(aliases[0])
            if existing != aliases[0].upper():
                existing = None
            if existing:
                for alias in aliases:
                    words.setdefault(alias, existing)
                coverage[relative(folder)] = existing
                continue
            failures = []
            for paths in image_takes(folder):
                try:
                    track = extract_images(model, (cv2.imread(str(p)) for p in paths), folder.name)
                except ValueError as error:
                    failures.append(str(error))
                    continue
                gloss = aliases[0].upper()
                bank[gloss] = track
                words[aliases[0]] = gloss
                for alias in aliases:
                    words.setdefault(alias, gloss)
                sources[gloss] = {"dataset": "ISL-CSLRT", "frames": [relative(p) for p in paths]}
                coverage[relative(folder)] = gloss
                break
            else:
                excluded.append({"source": relative(folder), "reason": "; ".join(failures) or "No ordered image take with at least two frames"})

        for folder in sorted(AMRITA_CLIPS_DIR.iterdir()):
            if not folder.is_dir():
                continue
            original = re.sub(r"^\d+\.", "", folder.name).lower()
            word = AMRITA_NAMES.get(original, original)
            aliases = AMRITA_ALIASES.get(original, [word])
            existing = next((words[alias] for alias in aliases if alias in words), None)
            if existing:
                for alias in aliases:
                    words[alias] = existing
                coverage[relative(folder)] = existing
                continue
            failures = []
            for path in sorted(folder.glob("*.mp4")):
                try:
                    track = extract_images(model, video_images(path), word)
                except ValueError as error:
                    failures.append(str(error))
                    continue
                gloss = word.upper()
                bank[gloss] = track
                for alias in aliases:
                    words[alias] = gloss
                sources[gloss] = {"dataset": "Amrita SLR", "video": relative(path)}
                coverage[relative(folder)] = gloss
                break
            else:
                excluded.append({"source": relative(folder), "reason": "; ".join(failures) or "No video files"})

    # Save only after processing completes so failed builds keep the previous bank.
    destination = ISL_MOTION_BANK_PATH.parent
    destination.mkdir(parents=True, exist_ok=True)
    staged = destination / "isl_motion.build.npz"
    np.savez_compressed(staged, **bank)
    staged.replace(ISL_MOTION_BANK_PATH)
    manifest = {"words": dict(sorted(words.items())), "tracks": sources,
                "dataset_coverage": coverage, "excluded": excluded}
    (destination / "word_vocabulary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {len(bank)} signs, {len(words)} accepted entries; {len(excluded)} excluded folders.", flush=True)


if __name__ == "__main__":
    main()
