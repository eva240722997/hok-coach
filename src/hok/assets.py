"""Official public reference lists for the mainland client (hero, item and spell names).

Used for the per-match hero roster, the speech-recognition vocabulary and, later,
the icon galleries. Checked 2026-12-16: all three endpoints answer without login.
"""

from __future__ import annotations

import csv
import io
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .paths import ASSETS, KB

BASE = "https://pvp.qq.com/web201605/js"
LISTS = {"heroes": "herolist.json", "items": "item.json", "summoner_spells": "summoner.json"}
AVATAR = "https://game.gtimg.cn/images/yxzj/img201606/heroimg/{ename}/{ename}.jpg"
# Avatar for a hero's n-th skin (1..), not downloaded here because the minimap shows the default avatar:
#   https://game.gtimg.cn/images/yxzj/img201606/heroimg/{ename}/{ename}-smallskin-{n}.jpg
WIKI_API = "https://honor-of-kings.fandom.com/api.php"


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=40) as resp:
        return resp.read()


def sync() -> dict[str, int]:
    out_dir = ASSETS / "official"
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, filename in LISTS.items():
        req = urllib.request.Request(f"{BASE}/{filename}", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        (out_dir / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        counts[name] = len(data)
    return counts


def sync_avatars() -> dict[str, int]:
    """Default avatar of every hero in heroes.json: the picture the minimap shows."""
    heroes = json.loads((ASSETS / "official" / "heroes.json").read_text(encoding="utf-8"))
    out_dir = ASSETS / "official" / "avatars"
    out_dir.mkdir(parents=True, exist_ok=True)

    def fetch(ename: int) -> str:
        dst = out_dir / f"{ename}.jpg"
        if dst.exists() and dst.stat().st_size > 500:
            return "kept"
        try:
            dst.write_bytes(_get(AVATAR.format(ename=ename)))
            return "downloaded"
        except OSError:
            return "failed"

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(fetch, [h["ename"] for h in heroes]))
    return {k: results.count(k) for k in ("kept", "downloaded", "failed")}


def sync_global_icons() -> dict[str, int]:
    """Icons of the global version where they differ from the mainland avatar.

    kb/heroes.csv names the wiki image for each such hero. The icons are fetched
    from the Honor of Kings Fandom wiki and stored as 100x100 JPEGs named by the
    official hero id, or `global_<name>` for a hero that exists only there.
    """
    from PIL import Image

    out_dir = ASSETS / "global" / "icons"
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted: dict[str, str] = {}  # wiki file name -> output stem
    with (KB / "heroes.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["wiki_icon"]:
                wanted[row["wiki_icon"]] = row["ename"] or "global_" + row["en_name"].lower()

    urls: dict[str, str] = {}
    names = sorted(wanted)
    for i in range(0, len(names), 40):
        titles = "|".join("File:" + n for n in names[i : i + 40])
        query = f"{WIKI_API}?action=query&prop=imageinfo&iiprop=url&format=json&titles={urllib.parse.quote(titles)}"
        for page in json.loads(_get(query).decode("utf-8"))["query"]["pages"].values():
            if "imageinfo" in page:
                urls[page["title"][5:].replace(" ", "_")] = page["imageinfo"][0]["url"]

    counts = {"kept": 0, "downloaded": 0, "failed": 0}
    for name, stem in wanted.items():
        dst = out_dir / f"{stem}.jpg"
        if dst.exists():
            counts["kept"] += 1
            continue
        try:
            icon = Image.open(io.BytesIO(_get(urls[name]))).convert("RGBA")
        except (KeyError, OSError):
            counts["failed"] += 1
            continue
        flat = Image.new("RGBA", icon.size, (0, 0, 0, 255))  # transparent corners become black
        flat.alpha_composite(icon)
        flat.convert("RGB").resize((100, 100), Image.LANCZOS).save(dst, quality=95)
        counts["downloaded"] += 1
    return counts


def split_two_face_avatars() -> int:
    """Single-face pictures for heroes whose official avatar shows two characters.

    元流之子 can be played as a boy or a girl, and the official avatar of each
    form shows both, split along the diagonal (boy top right, girl bottom left).
    The game's minimap shows only the one in play, so each half is stored as its
    own picture in data/assets/minimap/variants/, where the synthetic generator
    picks up extra pictures per hero.
    """
    from PIL import Image

    heroes = json.loads((ASSETS / "official" / "heroes.json").read_text(encoding="utf-8"))
    out_dir = ASSETS / "minimap" / "variants"
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for h in heroes:
        if not h["cname"].startswith("元流之子"):
            continue
        img = Image.open(ASSETS / "official" / "avatars" / f"{h['ename']}.jpg").convert("RGB")
        w, hgt = img.size
        k = 0.64  # each face fills about this share of the picture
        halves = {"girl": (0, round(hgt * (1 - k)), round(w * k), hgt), "boy": (round(w * (1 - k)), 0, w, round(hgt * k))}
        for name, box in halves.items():
            img.crop(box).resize((100, 100), Image.LANCZOS).save(out_dir / f"{h['ename']}_{name}.jpg", quality=95)
            n += 1
    return n
