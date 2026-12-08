"""
Download the photo model's training data and merge it into one YOLO dataset
(Step 3). Needs ROBOFLOW_API_KEY (private key) in .env and requirements-ml.txt.

    python scripts/prepare_yolo_data.py              # download what is missing, then merge
    python scripts/prepare_yolo_data.py --merge-only # re-merge already downloaded data
    python scripts/prepare_yolo_data.py --cap 1500   # max images per class in train

What it does:
  1. For every public Roboflow Universe dataset in DATASETS: reads its class
     names, skips it if none of them is useful to us, else downloads its
     latest version in YOLOv8 format to data/yolo/raw/ (once; reruns reuse it).
  2. Maps each dataset's classes to ours (app/ml/yolo_data.py RULES: by name).
  3. Merges everything into data/yolo/merged/: duplicate images across
     datasets are removed (perceptual hash; a validation/test photo never
     also appears in training), classes are balanced, a dataset without its
     own validation/test split gives 10% / 10% of its photos to them.
  4. Writes data/yolo/dataset_report.md: what came from where, under which
     licence, and how many examples each class has.

Then: python scripts/train_yolo.py
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ml.yolo_data import (CLASSES, Balancer, MergeStats, class_map, data_yaml, dataset_splits,
                              map_class, remap_label_text)

ROOT = Path(__file__).resolve().parents[1] / "data" / "yolo"            # reports (small, committed)
# The images themselves (a few GB) can live outside the repo / OneDrive:
#   PowerShell:  $env:ACCESSMAP_YOLO_DIR = "C:\accessmap-yolo"
WORK = Path(os.environ.get("ACCESSMAP_YOLO_DIR") or ROOT)
RAW, MERGED = WORK / "raw", WORK / "merged"
MAX_PROJECT_IMAGES = 20000

# Public Roboflow Universe datasets (workspace, project). Found by searching
# Universe for ramps, stairs, handrails, lifts, doors and accessibility
# signs; a dataset whose classes map to nothing is skipped automatically.
DATASETS = [
    ("barrierfree", "accessibility-object-detection-lrrth"),
    ("practicalai-junur", "entrance-accessibility-2"),
    ("sovar-sfwov", "accessibility-barriers"),
    ("ranggas-workspace-avveg", "accessibility_detection"),
    ("testworkspace-pzhbu", "disabilities"),
    ("c112156211", "-ognxn"),
    ("itlabroom", "stairs-handrail-detector"),
    ("itlabroom", "handrail-ofama"),
    ("yolov5-mq5nd", "stair-elevator"),
    ("smart-cane-part-2", "elevator-kaxc1"),
    ("finalproject-kqqyh", "elevator_door_validate"),
    ("escalator-dataset", "escalator-data"),
    ("doordetection-sy0au", "door-stairs-chairs-toiletdetection"),
    ("freerjoseph-yahoo-co-uk", "door---stair-detection"),
    ("md-rafi-islam", "staircasedetection"),
    ("projectscomputervison", "stairs-detection-u8xtl"),
    ("bekhzod-olimov", "disabled-sign-detection"),
    ("disabled-parking-sign", "disabled-parking-sign-k66on"),
    ("test-rljih", "apd-symbols"),
    ("i-see-the-sign", "i-see-the-sign-part-icons"),
    ("visuallyimpairedenvironment", "etec-env-tfgac"),
    ("indoor5", "final-indoor"),
    # more ramps (the scarcest class after the first run: 366 training boxes)
    ("msc-ai", "ramp-detection-0ljkj"),
    ("ramp-5cb74", "ramp-ync8p"),
    ("yolo-cquvr", "rampver2-h649r"),
    ("peiqi-liu", "ramp-ietjs"),
    ("robofest", "slope-and-ramp-detection"),
    ("projectsidewalk", "curbramp"),
]

# Class names that mean something else in one particular dataset.
# The escalator dataset's "Steps" are ESCALATOR steps: as "stairs" they
# would teach the model that every mall escalator is a staircase.
OVERRIDES: dict[str, dict[str, str | None]] = {
    "escalator-dataset__escalator-data": {"Steps": "escalator", "Handrail": None, "Ground": None},
}
HELD_OUT_CAP = 600         # validation / test images per class (keeps them balanced and quick)


def _safe(e: Exception, key: str) -> str:
    """An error message with the API key removed (URLs in errors carry it)."""
    return f"{type(e).__name__}: {str(e).replace(key, '***')[:160]}" if key else f"{type(e).__name__}: {e}"


def project_info(ws: str, project: str, key: str) -> dict:
    import requests
    r = requests.get(f"https://api.roboflow.com/{ws}/{project}", params={"api_key": key}, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}")
    return r.json()


def project_info_sdk(ws: str, project: str, key: str) -> dict:
    """The same facts through the roboflow package (if the REST call is refused)."""
    from roboflow import Roboflow
    proj = Roboflow(api_key=key).workspace(ws).project(project)
    versions = [{"id": f"{ws}/{project}/{getattr(v, 'version', '')}"} for v in proj.versions()]
    classes = getattr(proj, "classes", {}) or {}
    return {"project": {"type": getattr(proj, "type", None), "classes": dict(classes) if isinstance(classes, dict)
                        else {c: 0 for c in classes}, "images": getattr(proj, "images", 0), "name": getattr(proj, "name", "")},
            "versions": versions}


def latest_version(info: dict) -> int | None:
    numbers = []
    for v in info.get("versions") or []:
        try:
            numbers.append(int(str(v.get("id", "")).rsplit("/", 1)[-1]))
        except ValueError:
            continue
    return max(numbers) if numbers else None


def download(ws: str, project: str, key: str, log: list[str]) -> Path | None:
    folder = RAW / f"{ws}__{project}"
    if (folder / "data.yaml").exists():
        log.append(f"{ws}/{project}: already downloaded")
        return folder
    try:
        info = project_info(ws, project, key)
    except Exception as e:
        try:
            info = project_info_sdk(ws, project, key)
        except Exception as e2:
            log.append(f"{ws}/{project}: SKIPPED, cannot read it ({_safe(e, key)}; {_safe(e2, key)})")
            return None
    proj = info.get("project") or {}
    names = list((proj.get("classes") or {}).keys())
    useful = sorted({c for c in (map_class(n) for n in names) if c})
    if proj.get("type") not in (None, "object-detection", "instance-segmentation"):
        log.append(f"{ws}/{project}: SKIPPED, a {proj.get('type')} project")
        return None
    if names and not useful:
        log.append(f"{ws}/{project}: SKIPPED, no useful classes in {names[:12]}")
        return None
    if (proj.get("images") or 0) > MAX_PROJECT_IMAGES:
        log.append(f"{ws}/{project}: SKIPPED, too big ({proj.get('images')} images)")
        return None
    version = latest_version(info)
    if version is None:
        log.append(f"{ws}/{project}: SKIPPED, no published version")
        return None
    try:
        from roboflow import Roboflow
        rf = Roboflow(api_key=key)
        rf.workspace(ws).project(project).version(version).download("yolov8", location=str(folder), overwrite=False)
    except Exception as e:
        log.append(f"{ws}/{project}: SKIPPED, download failed ({_safe(e, key)})")
        return None
    meta = {"workspace": ws, "project": project, "version": version, "name": proj.get("name", ""),
            "license": proj.get("license", "") or info.get("license", ""), "classes": names,
            "url": f"https://universe.roboflow.com/{ws}/{project}"}
    (folder / "source.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log.append(f"{ws}/{project}: downloaded v{version} ({proj.get('images', '?')} images; useful: {', '.join(useful)})")
    return folder


def read_names(folder: Path) -> list[str]:
    import yaml
    names = yaml.safe_load((folder / "data.yaml").read_text(encoding="utf-8")).get("names", [])
    return list(names.values()) if isinstance(names, dict) else list(names)


def image_hash(path: Path) -> str:
    try:
        import imagehash
        from PIL import Image
        with Image.open(path) as im:
            return str(imagehash.phash(im.convert("RGB")))
    except Exception:
        return hashlib.sha1(path.read_bytes()).hexdigest()


def merge(folders: list[Path], cap: int) -> tuple[MergeStats, list[dict]]:
    if MERGED.exists():
        shutil.rmtree(MERGED)
    for split in ("train", "val", "test"):
        (MERGED / split / "images").mkdir(parents=True)
        (MERGED / split / "labels").mkdir(parents=True)
    stats, per_dataset = MergeStats(), []
    seen: set[str] = set()
    balancer = Balancer(cap)
    held_balancer = {"val": Balancer(HELD_OUT_CAP, 0.0), "test": Balancer(HELD_OUT_CAP, 0.0)}

    # collect every dataset's items first; held-out splits are written first
    # so a duplicate of a validation/test photo is dropped from training
    jobs = []
    for n, folder in enumerate(folders):
        names = read_names(folder)
        mapping = class_map(names, OVERRIDES.get(folder.name))
        splits = dataset_splits(folder)
        if "val" not in splits and "train" in splits:           # give it a validation share
            tr = splits["train"]
            splits["val"] = tr[::10]
            splits["train"] = [x for i, x in enumerate(tr) if i % 10]
        if "test" not in splits and "train" in splits:
            tr = splits["train"]
            splits["test"] = tr[::9]
            splits["train"] = [x for i, x in enumerate(tr) if i % 9]
        source = json.loads((folder / "source.json").read_text(encoding="utf-8")) if (folder / "source.json").exists() else {}
        entry = {"dataset": folder.name, "url": source.get("url", ""), "license": source.get("license", ""),
                 "mapping": {names[i]: CLASSES[j] for i, j in mapping.items()},
                 "dropped": [nm for i, nm in enumerate(names) if i not in mapping], "taken": 0}
        per_dataset.append(entry)
        for split in ("val", "test", "train"):
            for img, lab in splits.get(split, []):
                jobs.append((split, n, img, lab, mapping, entry))
    held = [j for j in jobs if j[0] != "train"]
    train = [j for j in jobs if j[0] == "train"]
    random.Random(0).shuffle(train)              # every dataset gets a fair share of each class cap
    jobs = held + train

    for split, n, img, lab, mapping, entry in jobs:
        if not mapping:
            continue
        text = lab.read_text(encoding="utf-8", errors="ignore") if lab.exists() else ""
        new_text, classes = remap_label_text(text, mapping)
        h = image_hash(img)
        if h in seen:
            stats.skipped_duplicates += 1
            continue
        if split == "train" and not balancer.take(classes):
            stats.skipped_capped += 1
            continue
        if split != "train" and (not classes or not held_balancer[split].take(classes)):
            continue                                     # held-out sets: photos with something to find, balanced
        seen.add(h)
        name = f"d{n:02d}_{img.stem[:60]}"
        shutil.copy2(img, MERGED / split / "images" / f"{name}{img.suffix.lower()}")
        (MERGED / split / "labels" / f"{name}.txt").write_text(new_text, encoding="utf-8")
        stats.images[split] += 1
        stats.backgrounds += not classes
        entry["taken"] += 1
        for c in classes:
            stats.boxes[split][CLASSES[c]] += 1
    (MERGED / "data.yaml").write_text(data_yaml(MERGED), encoding="utf-8")
    return stats, per_dataset


def report(stats: MergeStats, per_dataset: list[dict], log: list[str]) -> str:
    lines = ["# Photo model training data", "",
             f"Images: train {stats.images['train']}, validation {stats.images['val']}, test {stats.images['test']} "
             f"({stats.backgrounds} background photos with nothing to find; {stats.skipped_duplicates} duplicates "
             f"removed; {stats.skipped_capped} skipped to balance classes).", "",
             "| Class | train boxes | validation boxes | test boxes |", "|---|---|---|---|"]
    for c in CLASSES:
        lines.append(f"| {c} | {stats.boxes['train'][c]} | {stats.boxes['val'][c]} | {stats.boxes['test'][c]} |")
    lines += ["", "## Sources", "", "| Dataset | Licence | Photos used | Classes used | Classes dropped |",
              "|---|---|---|---|---|"]
    for d in per_dataset:
        used = ", ".join(f"{k} -> {v}" for k, v in d["mapping"].items()) or "none"
        lines.append(f"| [{d['dataset']}]({d['url']}) | {d['license'] or '?'} | {d['taken']} | {used} | "
                     f"{', '.join(map(str, d['dropped'][:8])) or '-'} |")
    lines += ["", "## Download log", ""] + [f"- {x}" for x in log]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--cap", type=int, default=1500, help="max training images per class")
    args = ap.parse_args()

    log: list[str] = []
    if not args.merge_only:
        from app.config import settings
        key = settings.roboflow_api_key or ""
        if not key:
            sys.exit("ROBOFLOW_API_KEY is not set in .env (use the PRIVATE key).")
        RAW.mkdir(parents=True, exist_ok=True)
        for ws, project in DATASETS:
            download(ws, project, key, log)
            print(log[-1])
    folders = sorted(p for p in RAW.iterdir() if (p / "data.yaml").exists()) if RAW.exists() else []
    if not folders:
        sys.exit("Nothing downloaded: see the messages above.")
    print(f"\nmerging {len(folders)} datasets ...")
    stats, per_dataset = merge(folders, args.cap)
    text = report(stats, per_dataset, log)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "dataset_report.md").write_text(text, encoding="utf-8")
    print("\n" + "\n".join(text.splitlines()[:16]))
    print(f"\nFull report: {ROOT / 'dataset_report.md'}\nNext: python scripts/train_yolo.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
