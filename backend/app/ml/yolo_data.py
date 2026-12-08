"""
The photo model's training data (Step 3): many public Roboflow Universe
datasets, each with its own class names, merged into ONE YOLO dataset with
our classes. No network here (scripts/prepare_yolo_data.py downloads).

Our detector classes are things a camera can see. Several are not features
by themselves; the image agent combines them with the photo's scene (CLIP):

    ramp, stairs, handrail, lift      -> the features of the same name
    wheelchair_symbol                 -> an accessible toilet sign in a restroom
                                         scene, a parking sign in a parking scene
    accessible_parking_sign           -> accessible_parking_sign
    escalator                         -> nothing (taught so it is not called a lift)
    door                              -> with a ramp and no stairs: step-free entrance

Class names in the source datasets are matched by RULES (first match wins),
so a new dataset needs no code: "Stair-Railing" -> handrail, "elevator door"
-> lift, "Disabled Parking Sign" -> accessible_parking_sign. A physical
wheelchair ("wheelchair", "person in wheelchair") is deliberately NOT a
wheelchair_symbol: only signs, symbols, logos and icons are.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

CLASSES = ["ramp", "stairs", "handrail", "lift", "escalator", "wheelchair_symbol",
           "accessible_parking_sign", "door"]

_SIGN = r"(sign|symbol|logo|icon|placard|pictogram|board)"
_DISABLED = r"(disab|handicap|wheel ?chair|accessib|isa\b|divyang)"
RULES: list[tuple[str, re.Pattern]] = [
    ("accessible_parking_sign", re.compile(rf"{_DISABLED}.*park|park.*{_DISABLED}")),
    ("wheelchair_symbol", re.compile(rf"{_DISABLED}.*{_SIGN}|{_SIGN}.*{_DISABLED}|^isa$")),
    ("escalator", re.compile(r"escalator")),
    ("lift", re.compile(r"elevator|\blifts?\b")),
    ("ramp", re.compile(r"\bramps?\b")),
    ("handrail", re.compile(r"hand ?rails?|railings?|grab ?bars?|banister")),
    ("stairs", re.compile(r"stair|\bsteps?\b|upstairs|downstairs")),
    ("door", re.compile(r"\bdoors?\b|doorway|entrance")),
]
# never mapped, whatever else they contain
NEVER = re.compile(r"^(no|not|without)[ _-]|\bno[ _-]?(ramp|stairs?|lift|elevator)\b|person|people|human|wheelchair user"
                   r"|^wheel ?chairs?$|toilet( bowl| seat)?$|car$|vehicle|handle|knob")


def map_class(name: str) -> str | None:
    """Source class name -> one of CLASSES, or None (dropped)."""
    n = " ".join(re.sub(r"[_\-./]+", " ", name.casefold()).split())
    if NEVER.search(n):
        return None
    for target, rx in RULES:
        if rx.search(n):
            return target
    return None


def class_map(names: list[str], overrides: dict[str, str | None] | None = None) -> dict[int, int]:
    """Source class ids -> our class ids, for the classes that map.
    overrides: per-dataset exceptions by exact class name (None = drop)."""
    overrides = overrides or {}
    out = {}
    for i, name in enumerate(names):
        target = overrides[str(name)] if str(name) in overrides else map_class(str(name))
        if target is not None:
            out[i] = CLASSES.index(target)
    return out


def remap_label_text(text: str, mapping: dict[int, int]) -> tuple[str, list[int]]:
    """One YOLO label file -> (remapped text, our class ids). Boxes of
    unmapped classes are dropped; polygon rows (segmentation exports) are
    turned into their bounding box so detection training can use them."""
    rows, classes = [], []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            src = int(float(parts[0]))
            coords = [float(x) for x in parts[1:]]
        except ValueError:
            continue
        if src not in mapping:
            continue
        if len(coords) > 4:                                   # polygon x1 y1 x2 y2 ...
            xs, ys = coords[0::2], coords[1::2]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            coords = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
        cx, cy, w, h = coords[:4]
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
            continue
        rows.append(f"{mapping[src]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        classes.append(mapping[src])
    return "\n".join(rows) + ("\n" if rows else ""), classes


@dataclass
class MergeStats:
    images: dict[str, int] = field(default_factory=lambda: {"train": 0, "val": 0, "test": 0})
    boxes: dict[str, dict[str, int]] = field(default_factory=lambda: {s: {c: 0 for c in CLASSES}
                                                                      for s in ("train", "val", "test")})
    skipped_duplicates: int = 0
    skipped_capped: int = 0
    backgrounds: int = 0


class Balancer:
    """Keeps any one class (stairs datasets are plentiful) from swamping the
    rest: an image is taken while at least one of its classes is below the
    cap. Images with no mapped boxes are kept as background examples, up
    to a share of the total (they teach the model what is NOT a ramp)."""

    def __init__(self, cap_per_class: int, background_share: float = 0.08):
        self.cap = cap_per_class
        self.background_share = background_share
        self.images_with = {c: 0 for c in range(len(CLASSES))}
        self.taken = 0
        self.backgrounds = 0

    def take(self, classes: list[int]) -> bool:
        if not classes:
            if self.backgrounds < self.background_share * max(self.taken, 1):
                self.backgrounds += 1
                self.taken += 1
                return True
            return False
        present = set(classes)
        if all(self.images_with[c] >= self.cap for c in present):
            return False
        for c in present:
            self.images_with[c] += 1
        self.taken += 1
        return True


SPLIT_DIRS = {"train": "train", "valid": "val", "val": "val", "test": "test"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def dataset_splits(root: Path) -> dict[str, list[tuple[Path, Path]]]:
    """A downloaded YOLO dataset -> {our split: [(image, label file)]}."""
    out: dict[str, list[tuple[Path, Path]]] = {}
    for src_split, split in SPLIT_DIRS.items():
        images = root / src_split / "images"
        if not images.is_dir():
            continue
        for img in sorted(images.iterdir()):
            if img.suffix.lower() in IMAGE_SUFFIXES:
                out.setdefault(split, []).append((img, root / src_split / "labels" / f"{img.stem}.txt"))
    return out


def data_yaml(merged: Path) -> str:
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    return (f"path: {merged.resolve().as_posix()}\ntrain: train/images\nval: val/images\ntest: test/images\n"
            f"names:\n{names}\n")
