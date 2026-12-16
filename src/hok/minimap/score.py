"""Score the minimap reader on every checked golden set.

    uv run python -m hok.minimap.score
    uv run python -m hok.minimap.score --det models/minimap_det_v3/weights/best.pt --id models/minimap_id_v2.pt

Reads the saved crops in data/golden/minimap/<set>/frames/, not the video, so a
score can be repeated exactly and after the video is gone, and compares the
reading with that set's labels.json. Each set is read three ways: with no
roster (any of the heroes), with the ten heroes of the match, and with the
roster per team. The rosters come from the "roster" field of labels.json.

A set may also hold verified.json: single avatars whose hero the user told us.
Each is read without a roster and reported on its own line, so a correction
from the user stays a test for every later model.

The last table says how far a hero name can be trusted at each confidence when
no roster is known: of the names given with that confidence, how many were right.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from .identify import WEIGHTS as ID_WEIGHTS
from .reader import DET_WEIGHTS, MinimapReader, Roster
from .review import GOLDEN, _base, score


BANDS = [(0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 1.01)]


def read_set(folder: Path, reader: MinimapReader, allowed: Roster = None) -> dict:
    """The reader's output on a golden set's saved crops, in the shape of pred.json."""
    labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    names = [f["image"] for f in labels["frames"]]
    crops = [cv2.imread(str(folder / "frames" / n)) for n in names]
    results = reader.read(crops, allowed)
    return {"frames": [{"image": n, "avatars": [a.to_dict() for a in avs]} for n, avs in zip(names, results)]}


def score_set(folder: Path, reader: MinimapReader, tag: str = "") -> dict[str, dict]:
    """Scores of one golden set under each roster setting it has the data for."""
    labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    roster = labels.get("roster")
    settings: dict[str, Roster] = {"open": None}
    if roster:
        settings["match"] = [h for team in roster.values() for h in team]
        settings["team"] = roster
    out = {}
    for name, allowed in settings.items():
        pred = folder / f"pred_{tag or 'score'}_{name}.json"
        pred.write_text(json.dumps(read_set(folder, reader, allowed), ensure_ascii=False, indent=1), encoding="utf-8")
        out[name] = score(pred, folder / "labels.json")
        if not tag:
            pred.unlink()
    return out


def check_verified(folder: Path, reader: MinimapReader) -> list[dict]:
    """How the reader does, with no roster, on the avatars of verified.json."""
    wanted = json.loads((folder / "verified.json").read_text(encoding="utf-8"))["avatars"]
    names = sorted({v["image"] for v in wanted})
    read = dict(zip(names, reader.read([cv2.imread(str(folder / "frames" / n)) for n in names], None)))
    out = []
    for v in wanted:
        near = [a for a in read[v["image"]] if abs(a.cx - v["cx"]) < v["w"] / 2 and abs(a.cy - v["cy"]) < v["h"] / 2]
        got = min(near, key=lambda a: abs(a.cx - v["cx"]) + abs(a.cy - v["cy"]), default=None)
        out.append(
            {
                "image": v["image"],
                "hero": v["hero"],
                "team": v["team"],
                "read_hero": got.hero if got else None,
                "read_conf": round(got.hero_conf, 2) if got else 0.0,
                "read_team": got.team if got else None,
                "right": bool(got) and _base(got.hero) == _base(v["hero"]) and got.team == v["team"],
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--det", type=Path, default=DET_WEIGHTS, help="detector weights")
    ap.add_argument("--id", type=Path, default=ID_WEIGHTS, help="identity weights")
    ap.add_argument("--tag", default="", help="keep each reading as pred_<tag>_<setting>.json")
    ap.add_argument("--mistakes", action="store_true", help="list every miss, false alarm and wrong team")
    args = ap.parse_args()
    reader = MinimapReader(args.det, args.id)
    print(f"detector {args.det}\nidentity {args.id}")
    total: dict[str, dict[str, int]] = {}
    hero_checks: list[tuple[float, bool]] = []
    for folder in sorted(p.parent for p in GOLDEN.glob("*/labels.json")):
        results = score_set(folder, reader, args.tag)
        first = results["open"]
        hero_checks += first["hero_checks"]
        print(
            f"\n{folder.name}: {first['frames']} frames | found {first['found']}/{first['golden']}"
            f" | false alarms {first['false_alarms']} | team right {first['team_right']}/{first['found']}"
        )
        for name, r in results.items():
            print(f"  hero, {name:5s} roster: {r['hero_right']}/{r['hero_known']} = {r['hero_accuracy']:.3f}")
            sums = total.setdefault(name, {})
            for key in ("golden", "found", "false_alarms", "team_right", "hero_known", "hero_right"):
                sums[key] = sums.get(key, 0) + r[key]
        if args.mistakes:
            for m in first["mistakes"]:
                if m[1] != "hero":
                    print("   ", m)
    if total:
        t = total["open"]
        print(
            f"\nall sets: found {t['found']}/{t['golden']} = {t['found'] / max(t['golden'], 1):.3f}"
            f" | precision {t['found'] / max(t['found'] + t['false_alarms'], 1):.3f}"
            f" | team {t['team_right'] / max(t['found'], 1):.3f}"
        )
        for name, t in total.items():
            print(f"  hero, {name:5s} roster: {t['hero_right']}/{t['hero_known']} = {t['hero_right'] / max(t['hero_known'], 1):.3f}")
    if hero_checks:
        print("\nhero names with no roster, by the reader's confidence:")
        for lo, hi in BANDS:
            band = [right for conf, right in hero_checks if lo <= conf < hi]
            if band:
                print(f"  {lo:.2f}-{min(hi, 1.0):.2f}: {sum(band):3d}/{len(band):3d} right = {sum(band) / len(band):.2f}")
    for folder in sorted(p.parent for p in GOLDEN.glob("*/verified.json")):
        checks = check_verified(folder, reader)
        print(f"\n{folder.name}, avatars the user named: {sum(c['right'] for c in checks)}/{len(checks)} right, no roster")
        for c in checks:
            print(
                f"  {'ok   ' if c['right'] else 'WRONG'} {c['image']} {c['team']} {c['hero']}:"
                f" read {c['read_team']} {c['read_hero']} {c['read_conf']:.2f}"
            )


if __name__ == "__main__":
    main()
