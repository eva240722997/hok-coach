from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import assets, fetch, library, paths, prep
from .schema.video import VideoKind

KINDS = [k.value for k in VideoKind if k is not VideoKind.ARTICLE]  # an article comes in through `hok text`


def _fmt_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def _resolve(ids: list[str], all_: bool) -> list:
    if all_:
        return [m for m in library.all_videos() if m.probe]  # the videos: an article has nothing to read off a picture
    return [library.load(i) for i in ids]


def cmd_inbox(args) -> int:
    rows = library.scan_inbox()
    if not rows:
        print("inbox is empty: put videos (or a urls.txt) in data/inbox/<kind>/")
        return 0
    failed = 0
    for item, meta, status in rows:
        print(f"{meta.id if meta else '-':16} {status:20} {item}")
        failed += meta is None
        if meta and not args.no_prep and "prep" not in meta.stages:
            out = prep.prep(meta)
            print(f"{'':16} prepared: {out}")
    return 1 if failed else 0


TEACHING_WORDS = ("guide", "tutorial", "how to", "tips", "explained", "coach", "learn", "教学", "教程", "思路", "攻略", "讲解", "技巧", "细节", "复盘")


def guess_kind(title: str) -> str:
    """Teaching if the title says so, else a player's own screen. A guess: `hok get --kind` overrides it."""
    low = title.lower()
    return "teaching" if any(w in low for w in TEACHING_WORDS) else "pro_pov"


def cmd_get(args) -> int:
    """Download each link, register it, tag it, prepare it."""
    try:
        start, end = fetch.parse_time(args.start), fetch.parse_time(args.end)
        urls = fetch.expand(args.urls, playlist=args.playlist, cookies_from_browser=args.cookies_from_browser)
    except (fetch.FetchError, ValueError) as e:
        print(f"failed: {e}")
        return 1
    failed = 0
    for url in urls:
        try:
            kind = args.kind
            if kind == "auto":
                seen = fetch.look(url, cookies_from_browser=args.cookies_from_browser).get("title") or ""
                kind = guess_kind(seen)
                print(f"kind: {kind}, from the title: {seen}", flush=True)
            meta, created = fetch.fetch(
                url,
                VideoKind(kind),
                title=args.title if len(urls) == 1 else None,
                max_height=args.max_height,
                start=start,
                end=end,
                subs=args.subs,
                cookies_from_browser=args.cookies_from_browser,
                say=lambda text: print(f"downloading: {text}", flush=True),
            )
        except fetch.FetchError as e:
            print(f"failed: {url}\n  {e}")
            failed += 1
            continue
        if created and (args.role or args.hero):
            meta.role = args.role or meta.role
            meta.heroes = sorted(set(meta.heroes) | set(args.hero or []))
            library.save(meta)
        p = meta.probe
        print(
            f"{meta.id}  {'added' if created else 'already in library'}  {meta.kind.value}  "
            f"{_fmt_duration(p.duration_s)} {p.width}x{p.height}@{p.fps:g} {p.vcodec}"
            f"{'' if p.acodec else ' (no sound)'}  {meta.title}"
        )
        if not args.no_prep and "prep" not in meta.stages:
            print(f"{'':16} prepared: {prep.prep(meta)}")
    return 1 if failed else 0


def cmd_add(args) -> int:
    target = args.target
    if target.startswith(("http://", "https://")):
        try:
            meta, created = fetch.fetch(target, VideoKind(args.kind), title=args.title)
        except fetch.FetchError as e:
            print(f"failed: {e}")
            return 1
    else:
        meta, created = library.add_file(Path(target), VideoKind(args.kind), title=args.title, move=args.move)
    print(f"{meta.id}  {'added' if created else 'already in library'}  {meta.title}")
    if not args.no_prep and "prep" not in meta.stages:
        print(f"prepared: {prep.prep(meta)}")
    return 0


def cmd_prep(args) -> int:
    for meta in _resolve(args.ids, args.all):
        if "prep" in meta.stages and not args.force:
            print(f"{meta.id}  already prepared (use --force to redo)")
            continue
        print(f"{meta.id}  {prep.prep(meta)}")
    return 0


def cmd_tag(args) -> int:
    meta = library.load(args.id)
    if args.kind:
        meta = library.set_kind(meta, VideoKind(args.kind))
    if args.role:
        meta.role = args.role
    if args.hero:
        meta.heroes = sorted(set(meta.heroes) | set(args.hero))
    if args.patch:
        meta.patch = args.patch
    if args.title:
        meta.title = args.title
    if args.notes:
        meta.notes = args.notes
    library.save(meta)
    print(meta.model_dump_json(indent=2, exclude={"probe", "stages"}))
    return 0


def cmd_list(args) -> int:
    metas = library.all_videos()
    if not metas:
        print("library is empty")
        return 0
    for m in metas:
        p = m.probe
        stages = ",".join(m.stages) or "-"
        if p is None:
            print(f"{m.id:16} {m.kind.value:10} {'':>7} text [{stages}] {m.title}")
            continue
        print(
            f"{m.id:16} {m.kind.value:10} {_fmt_duration(p.duration_s):>7} "
            f"{p.width}x{p.height}@{p.fps:g} [{stages}] {m.title}"
        )
    return 0


def cmd_assets(args) -> int:
    for name, n in assets.sync().items():
        print(f"{name}: {n}")
    print("avatars:", assets.sync_avatars())
    print("global icons:", assets.sync_global_icons())
    print("two-face avatars split:", assets.split_two_face_avatars())
    return 0


def _say_roster(r: dict) -> None:
    for m in r.get("matches") or [r]:
        which = f"match {m['match']} " if "match" in m else ""
        print(f"  {which}heroes ({r['source'].replace('_', ' ')}): {' '.join(h or '?' for h in m['ally'])} (me: {m['me'] or '?'}) vs {' '.join(h or '?' for h in m['enemy'])}")


def cmd_hud(args) -> int:
    """Find the HUD, read the ten heroes off the loading screen, read the numbers, fit the timeline."""
    from .hud import layout, read, roster  # here, not at the top: these load the models and the text recogniser

    for meta in _resolve(args.ids, args.all):
        lay = layout.layout_for(meta.id, redo=args.redo)
        print(f"{meta.id}: HUD found (clock in {lay.frames_in_game}/{lay.frames_checked} sampled frames{'' if lay.gold else ', gold not found'})")
        r = roster.roster_for(meta.id, redo=args.redo)
        if r:
            _say_roster(r)
        else:
            print("  heroes: no loading screen read; the scoreboard is tried after the text sweep")
        res = read.run(meta.id, args.fps)
        for m in res["timeline"]["matches"]:
            start = m["game_start_video_s"]
            began = "only a frozen picture" if start is None else f"starts at video {_fmt_duration(start)}" if start >= 0 else "already running when the video (or the clip) begins"
            print(f"  match {m['match']}: {began}, clock reaches {_fmt_duration(m['last_clock_s'])}, {len(m['segments'])} stretch(es)" + (f", picture frozen for {m['frozen_s']:.0f} s" if m["frozen_s"] else ""))
        print("  read rate in game:", res["read_rate_in_game"])
        if args.no_timers:
            continue
        from .hud import timers  # sweeps the whole video with text recognition: a few minutes

        t = timers.run(meta.id, tuple(args.lang))
        own = t["own_respawn"]
        kinds = {}
        for z in t["zones"]:
            kinds[z["kind"]] = kinds.get(z["kind"], 0) + 1
        print("  countdown places:", ", ".join(f"{n} {k}" for k, n in sorted(kinds.items())) or "none")
        if own:
            print("  own respawns:", ", ".join(f"{'at least ' if r.get('death_in_cut') else ''}{r['seconds']:.0f} s at video {_fmt_duration(r['death_t'])}" for r in own["respawns"]))
        if not r:  # the sweep is there now, and with it the scoreboard frames
            r = roster.roster_for(meta.id)
            if r:
                _say_roster(r)
            else:
                print("  heroes: no scoreboard with hero names in this video either")
    return 0


def cmd_map(args) -> int:
    """Read towers, camps, buffs, river monsters and minion waves off the minimap."""
    from .minimap import layers  # here: it loads the avatar and digit models

    for meta in _resolve(args.ids, args.all):
        print(meta.id)
        print(layers.describe(layers.run(meta.id, redo=args.redo)))
    return 0


def cmd_dead(args) -> int:
    """Read who is dead off the portraits beside the minimap."""
    from .hud import deaths  # here: it loads the avatar and digit models

    for meta in _resolve(args.ids, args.all):
        out = deaths.run(meta.id)
        if out:
            n = [len(f["enemy"]) for f in out["frames"]]
            print(f"{meta.id}: {len(n)} frames, a dead enemy shown in {sum(k > 0 for k in n)}, at most {max(n, default=0)} at once; teammates' portraits in the order {'、'.join(out['allies'])} (from {out['allies_from']['from']}) -> {deaths.STORE}")
    return 0


def cmd_coach(args) -> int:
    """What the coach says at one moment of a recorded game, or what it would be sent."""
    import json

    from .coach import agent

    for meta in _resolve(args.ids, False):
        try:
            game = agent.load(meta.id, args.role, args.hero)
        except (FileNotFoundError, ValueError) as e:
            print(e)
            return 1
        i = game.at_game(fetch.parse_time(args.at))
        if i is None:
            print(f"{meta.id}: no state at {args.at}")
            return 1
        coach = agent.Coach(model=args.model, effort=args.effort)
        if args.dry:
            fixed, now = coach.parts(game, i, [], game.states[i]["t"] - args.span, agent.stage_at(game.states[i]["g"]) if args.brief else None, agent.mode_of(args.mode))
            print(f"model {coach.model}, effort {coach.effort}, mode {args.mode}; rules and guide: {len(fixed)} characters (role {game.role or 'not known'}, hero {game.hero})\n")
            print(now)
            continue
        out = coach.tick(game, game.states[i]["t"], [], args.span, brief=args.brief, mode=agent.mode_of(args.mode))
        print(json.dumps(out, ensure_ascii=False, indent=1))
        if out.get("error"):
            return 1
    return 0


def cmd_presets(args) -> int:
    """The page's presets, a role and a hero of the player's own list, with what the coach knows of each hero."""
    from .coach import knowledge as K

    found = K.presets()
    if not found:
        print("no heroes listed: copy kb/player.example.yaml to kb/player.yaml and list the heroes played on each role")
        return 1
    for p in found:
        wide = 2 * len(p["name"]) - p["name"].count(" ")  # a Chinese character takes two columns
        print(p["name"] + " " * max(1, 16 - wide) + f"{p['cards']:>3}  " + (" · ".join(f"{name} {n}" for name, n in p["topics"].items()) or "no card about this hero yet: the coach teaches the role"))
    bare = [p["name"] for p in found if not p["cards"]]
    print(f"\n{len(found) - len(bare)} of {len(found)} presets have cards about the hero." + (f" Without: {'、'.join(bare)}. A teaching video of the hero fills one (the hok-kb skill)." if bare else ""))
    if args.all:
        mine = {p["hero"] for p in found}
        print("\ntaught and not on the list: " + ("、".join(f"{h} {sum(t.values())}" for h, t in K.taught().items() if h not in mine) or "none"))
    return 0


def cmd_judge(args) -> int:
    """The coach over a stretch of a recorded game, each call beside what the player did next; or the counts of runs already made."""
    import json

    from .coach import agent, judge

    metas = _resolve(args.ids, False)
    if args.score:
        for tag in args.score:
            found = [p for p in (library.video_dir(m.id) / judge.store(tag) for m in metas) if p.exists()]
            if not found:
                print(f"{tag}: no run saved under that name")
                return 1
            print(f"{tag} ({len(found)} game(s)): " + judge.summary(judge.total([judge.tally(json.loads(p.read_text(encoding='utf-8'))['rows']) for p in found])))
        return 0
    lo, hi = fetch.parse_time(args.start), fetch.parse_time(args.end)
    if lo is None or hi is None:
        print("give --from and --to (game time), or --score with the names of saved runs")
        return 1
    for meta in metas:
        try:
            rec = judge.Record.of(meta.id, args.role, args.hero)
        except (FileNotFoundError, ValueError) as e:
            print(e)
            return 1
        rows = []
        for row in judge.run(rec, lo, hi, args.every, agent.mode_of(args.mode), agent.Coach(model=args.model, effort=args.effort)):
            rows.append(row)
            print(judge.line(row), flush=True)
        path = library.video_dir(meta.id) / judge.store(args.tag)
        path.write_text(json.dumps({"video": meta.id, "mode": args.mode, "every": args.every, "model": args.model, "effort": agent.effort_of(args.model, args.effort), "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{meta.id}: {judge.summary(judge.tally(rows))} -> {path.name}")
        if rows and rows[-1]["out"].get("error"):
            print(f"stopped: {rows[-1]['out'].get('message') or rows[-1]['out']['error']}")
            return 1
    return 0


def cmd_serve(args) -> int:
    """The coach's page in a browser on this machine."""
    from .web import server

    if not server.port_free(args.port):
        print(f"port {args.port} is in use by another program; pick another with --port")
        return 1
    print(f"http://127.0.0.1:{args.port}  (model {args.model}, effort {args.effort or 'each model its own'}; Ctrl-C stops it)")
    server.serve(args.port, args.model, args.effort, open_page=args.open, voice_model=args.voice_model, live_lan=args.live_lan)
    return 0


def cmd_voice(args) -> int:
    """The voice model on this machine (Qwen3-TTS): run it here until Ctrl-C, say how it is, or stop it. The page's button does the same."""
    import os
    import shutil

    from .coach import voice as V

    local = V.LocalVoice()
    if args.what == "stop":
        print("stopped" if local.stop()["state"] == "off" else "it did not stop")
        return 0
    if args.what == "start" or (local.remote and args.what is None):  # on another computer its program is kept running: all there is to do from here is ask it to load the model
        try:
            local.start()
        except V.VoiceError as e:
            print(e.message)
            return 1
    state = local.state()
    if local.remote and args.what is None:
        args.what = "status"
    if args.what == "status" or state["state"] != "off":
        print(f"{local.url}: {state['state']}" + (f" ({state['note']})" if state["note"] else "") + (f", {state['model']}" if state["model"] else ""))
        for v in local.voices():
            print(f"  {v['id']}  {v['name']}")
        return 0
    uv = shutil.which("uv")
    if not uv:
        print("uv is not on the PATH")
        return 1
    V.VOICES.mkdir(parents=True, exist_ok=True)
    print(f"{local.url}  (the voices are the clips in {V.VOICES}; Ctrl-C stops it; the first run fetches the model)")
    os.execv(uv, [uv, "run", "--script", str(V.SERVICE), "--port", local.url.rsplit(":", 1)[-1], "--voices", str(V.VOICES)])  # the program takes this one's place: its Ctrl-C is the model's


def cmd_live(args) -> int:
    """A phone's or tablet's screen over adb: the devices, a look at one's screen, a recording of it. Watching only."""
    import subprocess
    import time

    from .live import screen as SC
    from .live import session as L

    try:
        _, version = SC.server()
        found = SC.devices()
    except SC.ScreenError as e:
        print(e.message)
        return 1
    if args.what is None:
        print(f"scrcpy {version}; adb sees {len(found)} device(s)" + ("" if found else ": plug one in with USB debugging on, or pair wireless debugging"))
        for d in found:
            known = "its HUD is known: a game on it can be read live" if d["ready"] and L.profile_for(d["serial"]) else "no recording of it has been read yet: `hok live record` a game first"
            print(f"  {d['serial']}  {d['model']}  {'ready' if d['ready'] else d['state']}  ({known})")
        return 0
    ready = [d for d in found if d["ready"]]
    serial = args.serial or (ready[0]["serial"] if len(ready) == 1 else None)
    if serial is None:
        print("no device is ready" if not ready else "more than one device: name one of " + ", ".join(d["serial"] for d in ready))
        return 1
    model = next((d["model"] for d in found if d["serial"] == serial), "")
    if args.what == "watch":
        screen = SC.Screen(serial)
        try:
            screen.start()
        except SC.ScreenError as e:
            print(e.message)
            return 1
        try:
            for _ in range(args.seconds):
                time.sleep(1)
                st = screen.status()
                print(f"  {st['up_s']:5.1f} s  {st['state']}  {st['size']}  {st['frames']} frames, {st['fps']} a second  unchanged for {st['still_s']} s  {st['error']}")
        finally:
            screen.stop()
        return 0
    rec = L.Recording(serial)
    try:
        rec.start()
    except SC.ScreenError as e:
        print(e.message)
        return 1
    print(f"recording the screen of {model or serial}, watching only (Ctrl-C ends it)")
    try:
        while rec.proc.poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:  # the terminal sent scrcpy the same Ctrl-C: let it close its file
        try:
            rec.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
    path = rec.stop()
    if path is None:
        print(f"nothing was recorded: {rec.said}")
        return 1
    saved = L.keep(path, serial, model)
    if not saved.get("id"):
        print(saved.get("message"))
        return 1
    print(f"{saved['id']}  {_fmt_duration(saved['duration_s'] or 0)}  {saved['title']}\nnext, to read it (and to let this device's games be read live):\n  " + " && ".join(saved["todo"]))
    return 0


def cmd_state(args) -> int:
    """Put what the readers wrote together into one game state a tick."""
    from . import state

    for meta in _resolve(args.ids, False):
        try:
            if args.at:
                import json

                s = state.at(state.build(meta.id, args.every), fetch.parse_time(args.at))
                if s is None:
                    print(f"{meta.id}: no state")
                elif args.full:
                    print(s.model_dump_json(exclude_defaults=True, indent=1))
                else:
                    print(json.dumps(state.brief(s), ensure_ascii=False, indent=1))
                continue
            out = state.run(meta.id, args.every)
        except FileNotFoundError as e:
            print(e)
            return 1
        events = ", ".join(f"{n} {k}" for k, n in sorted(out["events"].items())) or "no events"
        print(f"{meta.id}: {out['states']} states {out['every_s']:g} s apart in {out['matches']} match(es), {out['bytes'] // 1024} KB -> {out['file']}; {events}")
        if not out["deaths_read"]:
            print(f"   no state says who is dead: the portraits beside the minimap were not read. Run `uv run hok dead {meta.id}` and this again, or an enemy who is dead only counts as out of sight.")
        else:
            print(f"   who is dead is known in {out['deaths_read']} of the states (the rest: the minimap was not up, or something covered the portraits)")
    return 0


def cmd_subs(args) -> int:
    """Read the subtitles burned into a teaching video into transcript.json, or take its caption file."""
    if args.captions:
        from .knowledge import text

        failed = 0
        for meta in _resolve(args.ids, args.all):
            if not text.caption_files(meta.id) and meta.source.type == "url":
                try:  # not saved at download: ask the site once more
                    fetch.captions(meta)
                except fetch.FetchError as e:
                    print(f"{meta.id}: {e}")
            out = text.captions(meta.id, lang=args.lang, redo=args.redo)
            if "problem" in out:
                print(f"{meta.id}: {out['problem']}")
                failed += 1
            else:
                print(f"{meta.id}: {len(out['cues'])} lines, {out['characters']} characters, from {out['from']}")
        return 1 if failed else 0

    from .knowledge import subtitles  # here: it loads the text recogniser

    for meta in _resolve(args.ids, args.all):
        out = subtitles.run(meta.id, args.fps, redo=args.redo)
        if not out["bands"]:
            print(f"{meta.id}: no subtitles found")
            continue
        shown = sum(c["t1"] - c["t0"] for c in out["cues"])
        print(f"{meta.id}: {len(out['cues'])} lines, {out['characters']} characters, on screen for {_fmt_duration(shown)}")
    return 0


def cmd_text(args) -> int:
    """Register an article or pasted text as a source of knowledge cards."""
    from datetime import date

    from .knowledge import text

    target = args.target
    try:
        if target.startswith(("http://", "https://")):
            title, words = text.page(target)
            url, origin = args.url or target, None
        else:
            title, words = Path(target).stem, Path(target).expanduser().read_text(encoding="utf-8")
            url, origin = args.url, str(Path(target).expanduser().resolve())
    except (OSError, ValueError) as e:
        print(f"failed: {e}")
        return 1
    if args.show:  # the text alone on stdout, so that it can be saved to a file and trimmed
        print(f"# {args.title or title}", file=sys.stderr)
        print(words)
        return 0
    try:
        meta, created = text.add(
            words,
            title=args.title or title,
            author=args.author,
            url=url,
            origin=origin,
            published=date.fromisoformat(args.published) if args.published else None,
            role=args.role,
            heroes=args.hero,
        )
    except ValueError as e:
        print(f"failed: {e}")
        return 1
    n = meta.stages["text"].outputs
    print(f"{meta.id}  {'added' if created else 'already in library'}  {n['sentences']} sentences, {n['characters']} characters  {meta.title}")
    return 0


def cmd_backup(args) -> int:
    """Pack the hand-written knowledge (cards, outlines, guides) into one dated file under data/kb_backups."""
    import tarfile
    from datetime import datetime

    dest = paths.DATA / "kb_backups"
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"kb-{datetime.now():%Y%m%d-%H%M%S}.tgz"
    n = 0
    with tarfile.open(out, "w:gz") as tar:
        for folder in (paths.KB / "cards", paths.KB / "playbook"):
            for f in sorted(folder.rglob("*")) if folder.exists() else []:
                if f.is_file():
                    tar.add(f, arcname=str(f.relative_to(paths.ROOT)))
                    n += 1
    print(f"{out.relative_to(paths.ROOT)}: {n} files, {out.stat().st_size // 1024} KB")
    return 0


def cmd_script(args) -> int:
    """Print a teaching video's transcript for reading."""
    from .knowledge import cards

    for meta in _resolve(args.ids, False):
        words = cards.script(meta.id)
        if not words:
            print(f"{meta.id}: no transcript; run `hok subs {meta.id}` first", file=sys.stderr)
            return 1
        print(f"# {meta.id}  {meta.title}")
        print(words)
    return 0


def cmd_cards(args) -> int:
    """Check every knowledge card: it reads as a card, and its quote is in the cited video at the cited time."""
    from .knowledge import cards

    found, problems = cards.load(args.role, args.ids)
    more, tally = cards.check(found)
    for line in [*problems, *more]:
        print(line)
    print(f"{tally['cards']} cards, {tally['quotes']} quotes: {tally['word_for_word']} word for word, {tally['character_put_right']} with a misread character put right, {len(problems) + len(more)} problem(s)")
    return 1 if problems or more else 0


def cmd_playbook(args) -> int:
    """Write the study guide of a role from its outline and the cards."""
    from .knowledge import playbook

    if args.titles:
        print(playbook.titles(args.sources or [args.role, "all_roles"]))
        return 0
    text, problems, n = playbook.render(args.role)
    out = playbook.BOOKS / f"{args.role}.md"
    out.write_text(text)
    for line in problems:
        print(line)
    print(f"{out.relative_to(paths.ROOT)}: {n['chapters']} chapters, {n['points']} points, {n['cards']} cards from {n['videos']} sources, {n['left_out']} left out, {len(problems)} problem(s)")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hok", description="Honor of Kings coach: video library and pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("inbox", help="register and prepare everything in data/inbox")
    p.add_argument("--no-prep", action="store_true")
    p.set_defaults(fn=cmd_inbox)

    p = sub.add_parser(
        "get",
        help="download videos from links (YouTube, Bilibili, ...) into the library",
        description="Download each link at up to 1080p60 with sound, register it and prepare it. "
        "A link already in the library is not downloaded again.",
    )
    p.add_argument("urls", nargs="+", metavar="link")
    p.add_argument("--kind", choices=[*KINDS, "auto"], default="pro_pov", help="what the video is (default: pro_pov, a strong player's own screen); auto guesses teaching or pro_pov from each title")
    p.add_argument("--role", choices=["clash", "jungle", "mid", "farm", "roam"])
    p.add_argument("--hero", action="append", help="hero played or taught; repeat for several")
    p.add_argument("--title", help="title to store instead of the site's (one link only)")
    p.add_argument("--max-height", type=int, default=1080, help="largest picture height to take (default 1080)")
    p.add_argument("--from", dest="start", metavar="TIME", help="take the video from here: 90, 1:30 or 1:02:03")
    p.add_argument("--to", dest="end", metavar="TIME", help="take the video up to here")
    p.add_argument("--subs", action=argparse.BooleanOptionalAction, help="save subtitles too (default: only for teaching videos)")
    p.add_argument("--playlist", action="store_true", help="a playlist link means every video in it")
    p.add_argument("--cookies-from-browser", metavar="BROWSER", help="use this browser's sign-in, for videos that need one")
    p.add_argument("--no-prep", action="store_true")
    p.set_defaults(fn=cmd_get)

    p = sub.add_parser("add", help="register one video from a file path or a URL")
    p.add_argument("target")
    p.add_argument("--kind", choices=KINDS, required=True)
    p.add_argument("--title")
    p.add_argument("--move", action="store_true", help="move the file into the library instead of linking it")
    p.add_argument("--no-prep", action="store_true")
    p.set_defaults(fn=cmd_add)

    p = sub.add_parser("prep", help="extract audio, preview sheets and keyframes")
    p.add_argument("ids", nargs="*")
    p.add_argument("--all", action="store_true")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_prep)

    p = sub.add_parser("hud", help="read a video's clock, score, K/D/A, gold and the ten heroes; fit game time to video time")
    p.add_argument("ids", nargs="*")
    p.add_argument("--all", action="store_true")
    p.add_argument("--fps", type=float, default=2.0, help="frames read per second of video (default 2)")
    p.add_argument("--redo", action="store_true", help="find the HUD and the heroes again")
    p.add_argument("--no-timers", action="store_true", help="skip the countdown search (it reads the whole video's text)")
    p.add_argument("--lang", nargs="+", default=["en-US"], help="text recognition languages; zh-Hans en-US for the mainland client")
    p.set_defaults(fn=cmd_hud)

    p = sub.add_parser("map", help="read towers, camps, buffs, river monsters and minion waves off the minimap (after hud)")
    p.add_argument("ids", nargs="*")
    p.add_argument("--all", action="store_true")
    p.add_argument("--redo", action="store_true", help="read the video again instead of using minimap.json")
    p.set_defaults(fn=cmd_map)

    p = sub.add_parser("dead", help="read who is dead, and for how long, off the portraits beside the minimap (after hud and map)")
    p.add_argument("ids", nargs="*", help="video ids or unique prefixes")
    p.add_argument("--all", action="store_true", help="every pov video")
    p.set_defaults(fn=cmd_dead)

    p = sub.add_parser("state", help="one game state a tick from what hud, map and dead read (after them): state.jsonl")
    p.add_argument("ids", nargs="+")
    p.add_argument("--every", type=float, default=1.0, help="seconds of video between states (default 1)")
    p.add_argument("--at", metavar="TIME", help="print the state at this game time (6:40) instead of writing the file, in a few lines")
    p.add_argument("--full", action="store_true", help="with --at: every field, with confidence and age")
    p.set_defaults(fn=cmd_state)

    for name, fn, text in (
        ("coach", cmd_coach, "what the coach says at one moment of a game (after state)"),
        ("judge", cmd_judge, "the coach over a stretch of a game, each call beside what the player did next; every question is a paid call"),
        ("serve", cmd_serve, "the coach's page: the game plays, its state streams by, the coach speaks"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("--model", default="gpt-6.2-sol", help="the model that coaches: gpt-... through OpenAI (OPENAI_API_KEY), deepseek-... through DeepSeek (DEEPSEEK_API_KEY), claude-... through Anthropic (default gpt-6.2-sol; the page's menu has the others)")
        p.add_argument("--effort", default=None, choices=["none", "low", "medium", "high", "xhigh", "max"], help="how hard it thinks (default: low, which keeps a GPT call inside the tick; none for deepseek-flash, which is too slow when it thinks). none: no thinking, for the models that take it")
        p.set_defaults(fn=fn)
        if name == "coach":
            p.add_argument("ids", nargs="+")
            p.add_argument("--at", metavar="TIME", required=True, help="game time, such as 6:40")
            p.add_argument("--role", choices=["clash", "jungle", "mid", "farm", "roam"], help="the player's role, when the video is not tagged with one")
            p.add_argument("--hero", help="the hero the coach teaches (a preset of the page: 中路 妲己), when it is not to be the one read off the screen")
            p.add_argument("--dry", action="store_true", help="print what the model would be sent, and do not call it")
            p.add_argument("--span", type=float, default=5.0, metavar="S", help="the model is given every state of this many seconds up to the moment (default 5)")
            p.add_argument("--brief", action="store_true", help="also ask for the briefing of the stage the moment is in: how the player's hero and role play it")
            p.add_argument("--mode", default="coach", choices=["coach", "gold"], help="coach: the game as the guides teach it (default). gold: 极速刷钱, every call is about making gold fastest, against 1000 a minute")
        elif name == "judge":
            p.add_argument("ids", nargs="+")
            p.add_argument("--from", dest="start", metavar="TIME", help="game time of the first question, such as 1:00")
            p.add_argument("--to", dest="end", metavar="TIME", help="game time of the last")
            p.add_argument("--every", type=float, default=5.0, metavar="S", help="seconds of game time between questions (default 5)")
            p.add_argument("--mode", default="coach", choices=["coach", "gold"])
            p.add_argument("--role", choices=["clash", "jungle", "mid", "farm", "roam"], help="the player's role, when the video is not tagged with one")
            p.add_argument("--hero", help="the hero the coach teaches, when it is not to be the one read off the screen")
            p.add_argument("--tag", default="run", help="the run is saved beside the video as judge_<tag>.json (default run)")
            p.add_argument("--score", nargs="+", metavar="TAG", help="print the counts of runs already saved, summed over the videos named, and call no model")
        else:
            p.add_argument("--port", type=int, default=8791)
            p.add_argument("--open", action="store_true", help="open the page in the browser")
            p.add_argument("--voice-model", default="eleven_flash_v2_5", help="the ElevenLabs model that reads a call aloud (ELEVENLABS_API_KEY; without the key the page uses the browser's voice)")
            p.add_argument("--live-lan", action="store_true", help="live mode: let the page opened from another machine start, stop and see a device's screen too (by default only this machine's browser may)")

    p = sub.add_parser("voice", help="the voice model on this machine (Qwen3-TTS) that reads the coach's calls aloud: run it, say how it is, stop it")
    p.add_argument("what", nargs="?", choices=["status", "stop", "start"], help="status: how it is and its voices. stop: end it. start: load the model of a program that waits (another computer's, HOK_VOICE_URL). Neither: run it here until Ctrl-C")
    p.set_defaults(fn=cmd_voice)

    p = sub.add_parser("live", help="a phone's or tablet's screen over adb, watched and never touched: the devices, a look at one's screen, a recording of a game")
    p.add_argument("what", nargs="?", choices=["watch", "record"], help="watch: read the screen for a few seconds and say what arrives. record: record it into the library until Ctrl-C. Neither: list the devices")
    p.add_argument("serial", nargs="?", help="the device, when adb sees more than one")
    p.add_argument("--seconds", type=int, default=5, help="how long `watch` looks (default 5)")
    p.set_defaults(fn=cmd_live)

    p = sub.add_parser("subs", help="read a teaching video's burned-in subtitles into transcript.json")
    p.add_argument("ids", nargs="*")
    p.add_argument("--all", action="store_true")
    p.add_argument("--fps", type=float, default=4.0, help="readings a second")
    p.add_argument("--redo", action="store_true", help="recognise the video again instead of using subtitle_ocr.json; with --captions, replace the transcript there is")
    p.add_argument("--captions", action="store_true", help="for a video with no burned-in subtitles: make the transcript from the caption file saved beside it (subs.<lang>.vtt)")
    p.add_argument("--lang", help="with --captions: which caption file (default: the one with the most words)")
    p.set_defaults(fn=cmd_subs)

    p = sub.add_parser("text", help="register an article or pasted text as a source of knowledge cards")
    p.add_argument("target", help="a text file, or a link to a web page")
    p.add_argument("--title")
    p.add_argument("--author")
    p.add_argument("--url", help="where a text file came from, for the guide's links")
    p.add_argument("--published", metavar="YYYY-MM-DD", help="when it was published; the game changes, so old advice may not hold")
    p.add_argument("--role", choices=["clash", "jungle", "mid", "farm", "roam"])
    p.add_argument("--hero", action="append", help="hero it is about; repeat for several")
    p.add_argument("--show", action="store_true", help="print the text that would be stored and stop: look at what a web page gave before registering it")
    p.set_defaults(fn=cmd_text)

    p = sub.add_parser("presets", help="the coach's presets (a role and a hero of kb/player.yaml) and how many cards it has about each hero")
    p.add_argument("--all", action="store_true", help="also the heroes that have cards and are not on the player's list")
    p.set_defaults(fn=cmd_presets)

    p = sub.add_parser("backup", help="pack kb/cards and kb/playbook into a dated file under data/kb_backups")
    p.set_defaults(fn=cmd_backup)

    p = sub.add_parser("script", help="print a teaching video's transcript for reading")
    p.add_argument("ids", nargs="+")
    p.set_defaults(fn=cmd_script)

    p = sub.add_parser("cards", help="check the knowledge cards against the transcripts they quote")
    p.add_argument("ids", nargs="*", help="only the cards of these videos")
    p.add_argument("--role", choices=["clash", "jungle", "mid", "farm", "roam", "all_roles"], help="only the cards under kb/cards/<role>")
    p.set_defaults(fn=cmd_cards)

    p = sub.add_parser("playbook", help="write a role's study guide (kb/playbook/<role>.md) from its outline and the cards")
    p.add_argument("role", help="the outline to use: kb/playbook/<role>.outline.yaml")
    p.add_argument("--titles", action="store_true", help="print every card in one line, to write the outline from")
    p.add_argument("--sources", nargs="+", help="with --titles: the folders under kb/cards (default: the role and all_roles)")
    p.set_defaults(fn=cmd_playbook)

    p = sub.add_parser("tag", help="record what a video is about")
    p.add_argument("id")
    p.add_argument("--kind", choices=KINDS, help="what the video is; its id changes with it (pov_1a2b... becomes teach_1a2b...)")
    p.add_argument("--role", choices=["clash", "jungle", "mid", "farm", "roam"])
    p.add_argument("--hero", action="append")
    p.add_argument("--patch")
    p.add_argument("--title")
    p.add_argument("--notes")
    p.set_defaults(fn=cmd_tag)

    p = sub.add_parser("list", help="show the library")
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("assets", help="download the official hero, item and spell lists and the hero avatars")
    p.set_defaults(fn=cmd_assets)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
