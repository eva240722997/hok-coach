"""Fill kb/heroes.csv's `class`, `class2` and `lanes` columns from the game's official hero list.

    uv run python tools/official_heroes.py            # read the page, rewrite the three columns
    uv run python tools/official_heroes.py --file x   # from a copy of the page already on disk

The page (https://pvp.qq.com/web201605/js/herolist.json, the mainland site's own list) gives each hero a class
(`hero_type`, and a second one for some) and the lanes it is usually played on (`roles`, the main one first). Neither
is written from memory of the game: a hero the page does not have keeps empty columns, and the coach then knows
nothing of his class or lane.

The page gives numbers, not names. The classes are the site's own filter in its order (1 战士, 2 法师, 3 坦克, 4 刺客,
5 射手, 6 辅助). What the lane numbers mean was settled against the player's own list of who he plays where
(2026-12-17): all eight of his mid heroes have 3 first, three of his four farm-lane heroes have 4 (the fourth has 5),
and of his six junglers five have 2 among their lanes (the sixth is not on the page). That leaves 1 and 5 for the
clash lane and the roamer: the heroes with 5 alone are the supports, those with 1 the fighters and tanks, and both of
his clash-lane heroes have 1.
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from pathlib import Path

PAGE = "https://pvp.qq.com/web201605/js/herolist.json"
CLASS = {1: "战士", 2: "法师", 3: "坦克", 4: "刺客", 5: "射手", 6: "辅助"}
LANE = {"1": "clash", "2": "jungle", "3": "mid", "4": "farm", "5": "roam"}
COLUMNS = ("class", "class2", "lanes")
CSV = Path(__file__).resolve().parents[1] / "kb" / "heroes.csv"


def official(raw: bytes) -> dict[str, dict[str, str]]:
    """The page's heroes by their number: {"class", "class2", "lanes"} as the csv writes them."""
    out = {}
    for r in json.loads(raw.decode("utf-8-sig")):
        lanes = [LANE[x] for x in str(r.get("roles") or "").split("|") if x in LANE]
        out[str(r["ename"])] = {"class": CLASS.get(r.get("hero_type"), ""), "class2": CLASS.get(r.get("hero_type2"), ""), "lanes": "|".join(lanes)}
    return out


def fill(rows: list[dict], known: dict[str, dict[str, str]]) -> int:
    """Writes the three columns into the rows; says how many heroes the page had."""
    found = 0
    for row in rows:
        got = known.get(row.get("ename") or "")
        found += got is not None
        for c in COLUMNS:
            row[c] = got[c] if got else ""
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", help="a copy of the page on disk, instead of reading it from the site")
    args = ap.parse_args()
    if args.file:
        raw = Path(args.file).read_bytes()
    else:
        with urllib.request.urlopen(urllib.request.Request(PAGE, headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as r:  # noqa: S310  a fixed https address
            raw = r.read()
    with CSV.open(encoding="utf-8", newline="") as f:
        text = f.read()
    reader = csv.DictReader(text.splitlines())
    names, rows = list(reader.fieldnames or []), list(reader)
    found = fill(rows, official(raw))
    names += [c for c in COLUMNS if c not in names]
    with CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=names, lineterminator="\r\n" if "\r\n" in text else "\n")  # the file's own line ends: every line would count as changed otherwise
        w.writeheader()
        w.writerows(rows)
    print(f"{found} of {len(rows)} heroes are on the page; the rest keep empty columns")


if __name__ == "__main__":
    main()
