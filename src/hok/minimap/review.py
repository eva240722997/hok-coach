"""Pre-label real minimap frames so they can be checked by eye.

Samples minimap crops from a video, runs the reader on them and writes, under
data/golden/minimap/<video_id>/:

    frames/<seconds>.png   the minimap crops
    pred.json              what the reader said for each frame
    sheets/frames_*.png    enlarged minimaps with numbered boxes
    sheets/heroes_*.png    every detected avatar grouped by the hero it was read as

pred.json is a draft. The golden labels are labels.json: a copy of pred.json
with every mistake corrected after looking at the sheets.

    uv run python -m hok.minimap.review <video_id> --every 20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import library
from ..paths import DATA
from .background import BG_DIR
from ..frames import Box, read_crops
from .locate import box_for
from .identify import WEIGHTS as ID_WEIGHTS
from .reader import DET_WEIGHTS, Avatar, MinimapReader, Roster
from .synth import CJK_FONTS, crop_avatar, load_gallery

GOLDEN = DATA / "golden" / "minimap"
TEAM_BGR = {"ally": (255, 190, 60), "enemy": (60, 60, 255), "self": (80, 230, 80)}


def _signature(img: np.ndarray) -> np.ndarray:
    """Small zero-mean greyscale vector; the dot product of two is their correlation."""
    small = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
    x = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
    x -= x.mean()
    return x / (np.linalg.norm(x) + 1e-6)


def map_score(crop: np.ndarray, backgrounds: list[np.ndarray]) -> float:
    """How much the crop looks like a minimap: correlation with the closest clean background.

    Measured on one video: other footage scores about 0, a minimap half covered by
    a panel 0.35-0.45, a clear minimap 0.55-0.85. Brightness changes do not matter.
    """
    sig = _signature(crop)
    return max(float(sig @ b) for b in backgrounds)


def game_frames(video_id: str, box: Box, every_s: float, min_score: float = 0.25) -> list[tuple[float, np.ndarray]]:
    """Minimap crops taken every `every_s` seconds, keeping only frames that show the map."""
    backgrounds = [_signature(cv2.imread(str(p))) for p in sorted(BG_DIR.glob("*.png"))]
    return [
        (t, crop)
        for t, crop in read_crops(library.source_path(video_id), box, 1.0 / every_s)
        if map_score(crop, backgrounds) >= min_score
    ]


def _font(px: int) -> ImageFont.FreeTypeFont:
    for path in CJK_FONTS:
        try:
            return ImageFont.truetype(path, px)
        except OSError:
            continue
    return ImageFont.load_default()


def frame_sheet(items: list[tuple[float, np.ndarray, list[Avatar]]], zoom: float = 2.0, cols: int = 2) -> np.ndarray:
    """Per frame: the enlarged minimap as it is, the same with a numbered box per avatar, and the readings."""
    side = int(max(c.shape[1] for _, c, _ in items) * zoom)
    panel = 250
    cells = []
    for t, crop, avatars in items:
        raw = cv2.resize(crop, (side, side), interpolation=cv2.INTER_CUBIC)
        big = raw.copy()
        for i, a in enumerate(avatars):
            x0, y0 = int((a.cx - a.w / 2) * side), int((a.cy - a.h / 2) * side)
            x1, y1 = int((a.cx + a.w / 2) * side), int((a.cy + a.h / 2) * side)
            cv2.rectangle(big, (x0, y0), (x1, y1), TEAM_BGR[a.team], 1)
            cv2.putText(big, str(i + 1), (x0 + 2, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(big, str(i + 1), (x0 + 2, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cell = Image.new("RGB", (side * 2 + panel, side + 4), (20, 20, 20))
        cell.paste(Image.fromarray(raw[..., ::-1]), (0, 0))
        cell.paste(Image.fromarray(big[..., ::-1]), (side, 0))
        d = ImageDraw.Draw(cell)
        d.text((side * 2 + 6, 4), f"t={t:.0f}s  n={len(avatars)}", font=_font(17), fill=(255, 255, 120))
        for i, a in enumerate(avatars):
            hero = f" {a.hero} {a.hero_conf:.2f}" if a.hero else ""
            line = f"{i + 1} {a.team} {a.conf:.2f}{hero}"
            d.text((side * 2 + 6, 28 + i * 22), line, font=_font(16), fill=TEAM_BGR[a.team][::-1])
        cells.append(np.asarray(cell)[..., ::-1])
    while len(cells) % cols:
        cells.append(np.zeros_like(cells[0]))
    return np.vstack([np.hstack(cells[i : i + cols]) for i in range(0, len(cells), cols)])


def hero_sheet(items: list[tuple[float, np.ndarray, list[Avatar]]], tile: int = 72, per_row: int = 22) -> np.ndarray:
    """One row per hero: the official avatar, then every real crop that was read as that hero."""
    gallery = {h.cname: h.imgs[0] for h in load_gallery()}
    groups: dict[str, list[tuple[np.ndarray, Avatar]]] = {}
    for _, crop, avatars in items:
        for a in avatars:
            if a.hero:
                groups.setdefault(a.hero, []).append((crop_avatar(crop, a.cx, a.cy, a.w, a.h, size=tile), a))
    rows = []
    for hero, found in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        found.sort(key=lambda f: f[1].hero_conf)  # least certain first
        for start in range(0, len(found), per_row):
            row = Image.new("RGB", (190 + tile * (per_row + 1), tile + 18), (20, 20, 20))
            d = ImageDraw.Draw(row)
            if start == 0:
                d.text((4, 6), hero, font=_font(20), fill=(255, 255, 120))
                d.text((4, 34), f"{len(found)} crops", font=_font(15), fill=(200, 200, 200))
                ref = cv2.resize(gallery[hero], (tile, tile), interpolation=cv2.INTER_AREA)
                row.paste(Image.fromarray(ref[..., ::-1]), (190, 0))
            for k, (face, a) in enumerate(found[start : start + per_row]):
                x = 190 + tile * (k + 1) + 4
                row.paste(Image.fromarray(face[..., ::-1]), (x, 0))
                d.text((x + 2, tile + 1), f"{a.hero_conf:.2f}", font=_font(13), fill=TEAM_BGR[a.team][::-1])
            rows.append(np.asarray(row)[..., ::-1])
    return np.vstack(rows) if rows else np.zeros((10, 10, 3), np.uint8)


def prelabel(
    video_id: str,
    box: Box,
    every_s: float = 20,
    allowed: Roster = None,
    det_weights: Path = DET_WEIGHTS,
    id_weights: Path = ID_WEIGHTS,
    tag: str = "",
) -> Path:
    out = GOLDEN / video_id
    (out / "frames").mkdir(parents=True, exist_ok=True)
    sheets = out / ("sheets" + (f"_{tag}" if tag else ""))
    sheets.mkdir(exist_ok=True)
    for old in sheets.glob("*.png"):
        old.unlink()

    frames = game_frames(video_id, box, every_s)
    reader = MinimapReader(det_weights, id_weights)
    results = reader.read([c for _, c in frames], allowed)
    items = [(t, c, sorted(avs, key=lambda a: (a.cy, a.cx))) for (t, c), avs in zip(frames, results)]

    record = {"video_id": video_id, "box": list(box), "detector": str(det_weights), "identity": str(id_weights),
              "allowed": allowed, "frames": []}  # fmt: skip
    for t, crop, avatars in items:
        name = f"{t:07.1f}.png"
        cv2.imwrite(str(out / "frames" / name), crop)
        record["frames"].append({"t": t, "image": name, "avatars": [a.to_dict() for a in avatars]})
    pred = out / ("pred" + (f"_{tag}" if tag else "") + ".json")
    pred.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")

    for i in range(0, len(items), 6):
        cv2.imwrite(str(sheets / f"frames_{i // 6:02d}.png"), frame_sheet(items[i : i + 6]))
    if reader.ident:
        cv2.imwrite(str(sheets / "heroes.png"), hero_sheet(items))
    n = sum(len(a) for _, _, a in items)
    print(f"{len(items)} game frames, {n} avatars -> {pred}")
    return pred


def _base(hero: str | None) -> str | None:
    """Hero name without a form suffix: 元流之子(射手) and 元流之子(法师) are the same hero."""
    return hero.split("(")[0] if hero else hero


def _iou(a: dict, b: dict) -> float:
    ax0, ay0, ax1, ay1 = a["cx"] - a["w"] / 2, a["cy"] - a["h"] / 2, a["cx"] + a["w"] / 2, a["cy"] + a["h"] / 2
    bx0, by0, bx1, by1 = b["cx"] - b["w"] / 2, b["cy"] - b["h"] / 2, b["cx"] + b["w"] / 2, b["cy"] + b["h"] / 2
    inter = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
    return inter / (a["w"] * a["h"] + b["w"] * b["h"] - inter + 1e-9)


def score(pred_path: Path, labels_path: Path, min_iou: float = 0.5) -> dict:
    """Compare a reader's output with checked labels.

    A golden avatar marked `"hard": true` (only a sliver of ring showing, or
    something whose nature is unclear) is not counted: missing it is no miss,
    and a detection on it is no false alarm. Hero accuracy is counted over
    found avatars whose golden hero is known.
    """
    pred = {f["image"]: f["avatars"] for f in json.loads(Path(pred_path).read_text(encoding="utf-8"))["frames"]}
    gold = json.loads(Path(labels_path).read_text(encoding="utf-8"))["frames"]
    c = dict(frames=0, golden=0, found=0, missed=0, false_alarms=0, team_right=0, hero_known=0, hero_right=0)
    mistakes = []
    hero_checks = []  # (the reader's confidence in its hero, whether the hero was right)
    for frame in gold:
        if frame.get("skip"):
            continue
        c["frames"] += 1
        got = pred.get(frame["image"], [])
        want = [g for g in frame["avatars"] if not g.get("hard")]
        hard = [g for g in frame["avatars"] if g.get("hard")]
        pairs = sorted(((_iou(g, p), gi, pi) for gi, g in enumerate(want) for pi, p in enumerate(got)), reverse=True)
        g_used, p_used = {}, set()
        for iou, gi, pi in pairs:
            if iou < min_iou:
                break
            if gi not in g_used and pi not in p_used:
                g_used[gi] = pi
                p_used.add(pi)
        for gi, g in enumerate(want):
            c["golden"] += 1
            if gi not in g_used:
                c["missed"] += 1
                mistakes.append((frame["image"], "missed", g["team"], g.get("hero")))
                continue
            p = got[g_used[gi]]
            c["found"] += 1
            c["team_right"] += p["team"] == g["team"]
            if p["team"] != g["team"]:
                mistakes.append((frame["image"], "team", g["team"], p["team"]))
            if g.get("hero"):
                c["hero_known"] += 1
                c["hero_right"] += _base(p.get("hero")) == _base(g["hero"])
                hero_checks.append((p.get("hero_conf", 0.0), _base(p.get("hero")) == _base(g["hero"])))
                if _base(p.get("hero")) != _base(g["hero"]):
                    mistakes.append((frame["image"], "hero", g["hero"], f"{p.get('hero')} {p.get('hero_conf', 0):.2f}"))
        for pi, p in enumerate(got):
            if pi in p_used or any(_iou(h, p) >= 0.2 for h in hard):
                continue
            c["false_alarms"] += 1
            mistakes.append((frame["image"], "false alarm", p["team"], round(p["conf"], 2)))
    c["recall"] = round(c["found"] / max(c["golden"], 1), 4)
    c["precision"] = round(c["found"] / max(c["found"] + c["false_alarms"], 1), 4)
    c["team_accuracy"] = round(c["team_right"] / max(c["found"], 1), 4)
    c["hero_accuracy"] = round(c["hero_right"] / max(c["hero_known"], 1), 4)
    c["mistakes"] = mistakes
    c["hero_checks"] = hero_checks
    return c


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id")
    ap.add_argument("--box", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="default: find it")
    ap.add_argument("--every", type=float, default=20, help="seconds between sampled frames")
    ap.add_argument("--allowed", nargs="*", help="the heroes in this match, if known")
    ap.add_argument("--ally", nargs="*", help="the player's teammates")
    ap.add_argument("--enemy", nargs="*", help="the enemy team")
    ap.add_argument("--me", help="the player's own hero")
    ap.add_argument("--no-roster", action="store_true", help="do not take the heroes from the video's loading screen")
    ap.add_argument("--det", type=Path, default=DET_WEIGHTS, help="detector weights")
    ap.add_argument("--id", type=Path, default=ID_WEIGHTS, help="identity weights")
    ap.add_argument("--tag", default="", help="suffix for pred.json and the sheets folder")
    args = ap.parse_args()
    box = tuple(args.box) if args.box else box_for(args.video_id)
    allowed: Roster = args.allowed
    if args.ally and args.enemy and args.me:
        allowed = {"ally": args.ally, "enemy": args.enemy, "self": [args.me]}
    elif not allowed and not args.no_roster:
        from ..hud.roster import expand, roster_for  # the loading screen or the scoreboard names the ten heroes

        r = roster_for(args.video_id)
        if r and r["me"] and all(r["ally"]) and all(r["enemy"]):
            allowed = {"ally": expand([h for h in r["ally"] if h != r["me"]]), "enemy": expand(r["enemy"]), "self": expand([r["me"]])}
            print(f"heroes from the {r['source'].replace('_', ' ')}:", " ".join(r["ally"]), "|", " ".join(r["enemy"]), "| me:", r["me"])
    prelabel(args.video_id, box, args.every, allowed, args.det, args.id, args.tag)


if __name__ == "__main__":
    main()
