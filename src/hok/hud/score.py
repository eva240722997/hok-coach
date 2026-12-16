"""Score the HUD digit reader against the hand-checked frames in `data/golden/hud/`.

    uv run python -m hok.hud.score [--weights PATH]

For every field of every checked frame: right, wrong, missed (the frame shows a value and
the reader gave none) or made up (the reader gave a value where the frame shows none).
A wrong or made-up value is the costly kind, since nothing downstream can tell; a miss is
filled in from the neighbouring frames.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2

from .digits import WEIGHTS, DigitReader
from .layout import Layout
from .read import FIELDS
from .review import GOLDEN, read_frame, show


def score_set(folder: Path, reader: DigitReader) -> tuple[dict[str, Counter], list[str]]:
    labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    b = labels["boxes"]
    layout = Layout(tuple(b["clock"]), tuple(b["score"]), tuple(b["kda"]), tuple(b["gold"]) if b.get("gold") else None, 0, 0)
    counts = {f: Counter() for f in FIELDS}
    mistakes = []
    for fr in labels["frames"]:
        got = read_frame(reader, cv2.imread(str(folder / "frames" / fr["image"])), layout)
        for f in FIELDS:
            want, have = fr.get(f), got.get(f)
            kind = "right" if want == have else "missed" if have is None else "made_up" if want is None else "wrong"
            if want is None and have is None:
                kind = "right_none"
            counts[f][kind] += 1
            if kind in ("wrong", "missed", "made_up"):
                mistakes.append(f"{folder.name} {fr['image']} {f}: read {show(have, f)}, is {show(want, f)} ({kind})")
    return counts, mistakes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=WEIGHTS)
    ap.add_argument("--sets", nargs="*", help="set names; default: every set with a labels.json")
    args = ap.parse_args()
    reader = DigitReader(args.weights)
    folders = [GOLDEN / s for s in args.sets] if args.sets else sorted(p.parent for p in GOLDEN.glob("*/labels.json"))
    total = {f: Counter() for f in FIELDS}
    all_mistakes: list[str] = []
    for folder in folders:
        counts, mistakes = score_set(folder, reader)
        all_mistakes += mistakes
        print(folder.name)
        for f in FIELDS:
            c = counts[f]
            total[f] += c
            shown = c["right"] + c["wrong"] + c["missed"]
            print(f"  {f:6} right {c['right']}/{shown}  wrong {c['wrong']}  missed {c['missed']}  made up {c['made_up']}  (no value on screen: {c['right_none'] + c['made_up']})")
    if len(folders) > 1:
        print("all sets")
        for f in FIELDS:
            c = total[f]
            shown = c["right"] + c["wrong"] + c["missed"]
            print(f"  {f:6} right {c['right']}/{shown} = {c['right'] / max(shown, 1):.3f}  wrong {c['wrong']}  missed {c['missed']}  made up {c['made_up']}")
    for m in all_mistakes:
        print("  " + m)


if __name__ == "__main__":
    main()
