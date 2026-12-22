"""The floating buttons' places: what the tablet's window is sent and what it sends back when one is dragged."""

import math

from fastapi.testclient import TestClient

from hok.live import aim as A
from hok.web import server


class Quiet:
    model = "quiet"


def test_a_dragged_button_is_saved_though_the_minimap_named_another_hero(monkeypatch):
    # The app names no hero; the server's aim had read "韩信" off the minimap while 干将莫邪 was played. The list
    # was sent for the only calibrated hero and the save was refused: the button went back four seconds later.
    hero = next(iter(A.CALIB))
    monkeypatch.setattr(A, "CALIB", {hero: dict(A.CALIB[hero])})
    saved = {}
    monkeypatch.setattr(A, "save_preset", lambda h, **kw: saved.update({h: kw}))
    client = TestClient(server.create_app(Quiet()))
    moved = [{"skill": "auto", "label": "Kill", "x": 2000, "y": 800, "r": 82}, {"skill": "farm", "label": "清兵", "x": 2000, "y": 540, "r": 82}]
    for named in ({}, {"hero": "韩信"}):
        saved.clear()
        got = client.post("/api/aim/buttons", json={"buttons": moved} | named)
        assert got.status_code == 200 and got.json()["hero"] == hero
        assert [(b["skill"], b["x"], b["y"]) for b in saved[hero]["vbuttons"]] == [("auto", 2000.0, 800.0), ("farm", 2000.0, 540.0)]
        assert [(b["x"], b["y"]) for b in A.CALIB[hero]["vbuttons"]] == [(2000.0, 800.0), (2000.0, 540.0)]


def test_a_hero_without_a_preset_is_still_refused_when_several_are_calibrated(monkeypatch):
    hero = next(iter(A.CALIB))
    monkeypatch.setattr(A, "CALIB", {hero: dict(A.CALIB[hero]), "另一位": dict(A.CALIB[hero])})
    monkeypatch.setattr(A, "save_preset", lambda h, **kw: None)
    client = TestClient(server.create_app(Quiet()))
    assert client.post("/api/aim/buttons", json={"hero": "韩信", "buttons": [{"skill": "auto", "x": 1, "y": 2}]}).status_code == 404


def test_the_buttons_start_clear_of_the_games_own_and_of_each_other():
    # A button's window is a square 16 px wider all round than the button (the app's PAD_M) and takes every
    # touch inside it: its corners must not reach onto a skill button's ring, nor the lock onto the next button.
    calib = A.DEFAULT_CALIB["干将莫邪"]
    pads = {b["skill"]: b for b in calib["vbuttons"]}
    assert set(pads) == {"auto", "farm"}
    ring, margin, lock_h = 97.0, 16.0, 58.0
    for b in pads.values():
        half = b["r"] + margin
        for gx, gy in calib["buttons"].values():
            dx, dy = max(abs(gx - b["x"]) - half, 0.0), max(abs(gy - b["y"]) - half, 0.0)
            assert math.hypot(dx, dy) >= ring, (b["label"], gx, gy)
        assert half <= b["x"] <= calib["device"][0] - half and half <= b["y"] <= calib["device"][1] - half
    kill, farm = pads["auto"], pads["farm"]
    s3, ult = calib["buttons"]["3"], calib["buttons"]["ult"]
    assert s3[0] < kill["x"] < ult[0] and kill["y"] < min(s3[1], ult[1])  # above the gap between skill 3 and the ult
    assert farm["y"] + farm["r"] + margin <= kill["y"] - kill["r"] - margin - lock_h  # the lock sits between them
