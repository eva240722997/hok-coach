"""The tablet's way to the server (`adb reverse`), kept by the server itself."""

from types import SimpleNamespace

from hok.live import screen as SC
from hok.web import server as W

TABLET = "10.0.0.7:5555"


def an_adb(rules: str = "", connects: bool = True):
    calls: list[tuple] = []

    def adb(*args, serial=None, timeout=15.0):
        calls.append((serial, *args))
        if args[0] == "connect":
            return SimpleNamespace(stdout=f"connected to {args[1]}\n" if connects else f"failed to connect to {args[1]}\n", returncode=0)
        if args[:2] == ("reverse", "--list"):
            return SimpleNamespace(stdout=rules, returncode=0)
        return SimpleNamespace(stdout="8791\n", returncode=0)

    return adb, calls


def test_a_rule_that_is_there_is_left_alone(monkeypatch):
    monkeypatch.setattr(SC, "devices", lambda: [{"serial": TABLET, "ready": True}])
    adb, calls = an_adb("host-34 tcp:8791 tcp:8791\n")
    assert W.link(TABLET, 8791, adb=adb) == "kept"
    assert calls == [(TABLET, "reverse", "--list")]


def test_a_rule_that_is_gone_is_made_again_on_that_tablet(monkeypatch):
    monkeypatch.setattr(SC, "devices", lambda: [{"serial": "a-phone", "ready": True}, {"serial": TABLET, "ready": True}])
    adb, calls = an_adb("")  # the tablet came back from beyond the Wi-Fi: a new connection, no rules
    assert W.link(TABLET, 8791, adb=adb) == "made"
    assert calls == [(TABLET, "reverse", "--list"), (TABLET, "reverse", "tcp:8791", "tcp:8791")]


def test_a_rule_for_another_port_does_not_count(monkeypatch):
    monkeypatch.setattr(SC, "devices", lambda: [{"serial": TABLET, "ready": True}])
    adb, _ = an_adb("host-34 tcp:8000 tcp:8000\n")
    assert W.link(TABLET, 8791, adb=adb) == "made"


def test_a_tablet_adb_gave_up_is_connected_to_again_by_its_own_address(monkeypatch):
    monkeypatch.setattr(SC, "devices", lambda: [{"serial": "a-phone", "ready": True}])
    adb, calls = an_adb("")
    assert W.link(TABLET, 8791, adb=adb) == "made"
    assert calls[0] == (None, "connect", TABLET)


def test_a_tablet_that_is_away_is_away_and_nothing_else_is_touched(monkeypatch):
    monkeypatch.setattr(SC, "devices", lambda: [{"serial": "a-phone", "ready": True}, {"serial": TABLET, "ready": False}])
    adb, calls = an_adb("", connects=False)
    assert W.link(TABLET, 8791, adb=adb) == "away"
    assert calls == [(None, "connect", TABLET)]


def test_a_device_on_a_cable_is_never_connected_to(monkeypatch):
    monkeypatch.setattr(SC, "devices", lambda: [])
    adb, calls = an_adb("")
    assert W.link("R5CT0000000", 8791, adb=adb) == "away" and calls == []


def test_an_adb_that_does_not_answer_is_away(monkeypatch):
    monkeypatch.setattr(SC, "devices", lambda: [{"serial": TABLET, "ready": True}])

    def adb(*args, serial=None, timeout=15.0):
        raise SC.ScreenError("adb", "adb reverse 没有回应")

    assert W.link(TABLET, 8791, adb=adb) == "away"


# -- which tablet the server keeps linked ------------------------------------------------------------------


def a_keeper(monkeypatch, tmp_path, there: set, ready: tuple = (), note: str | None = None):
    """A server's look at the link: `there` are the devices that answer, `ready` those adb lists, `note` the file."""
    monkeypatch.setattr(SC, "devices", lambda: [{"serial": s, "ready": True} for s in ready])
    monkeypatch.setattr(W.L, "profile_for", lambda serial: object())
    file, asked = tmp_path / "live" / "tablet.txt", []
    if note:
        file.parent.mkdir()
        file.write_text(note + "\n")

    def link(serial, port):
        asked.append(serial)
        return "made" if serial in there else "away"

    return (lambda live: W.keep_link(live, 8791, link=link, last=file)), asked, file


def test_the_tablet_the_aim_plays_on_is_linked_and_its_address_kept(monkeypatch, tmp_path):
    look, asked, file = a_keeper(monkeypatch, tmp_path, there={TABLET}, ready=("a-phone", TABLET))
    live = {"aim_serial": TABLET}
    assert look(live) == 3.0 and asked == [TABLET] and live["link_serial"] == TABLET
    assert file.read_text() == TABLET + "\n"


def test_a_server_started_while_the_tablet_is_off_finds_it_again(monkeypatch, tmp_path):
    there: set = set()
    look, asked, _ = a_keeper(monkeypatch, tmp_path, there=there, note=TABLET)
    live: dict = {}
    assert look(live) == 10.0 and look(live) == 10.0 and asked == [TABLET, TABLET] and live["link"][1] == "away"
    there.add(TABLET)  # switched on again: adb lists it only once somebody has connected to it
    assert look(live) == 3.0 and live["link_serial"] == TABLET


def test_another_device_does_not_take_the_tablets_place_for_good(monkeypatch, tmp_path):
    there = {"a-phone"}
    look, _, file = a_keeper(monkeypatch, tmp_path, there=there, ready=("a-phone",), note=TABLET)
    live: dict = {}
    assert look(live) == 10.0 and live["link_serial"] == "a-phone"
    there.add(TABLET)
    assert look(live) == 3.0 and live["link_serial"] == TABLET and file.read_text() == TABLET + "\n"


def test_with_nothing_known_and_nothing_there_nothing_is_asked(monkeypatch, tmp_path):
    look, asked, file = a_keeper(monkeypatch, tmp_path, there=set())
    assert look({}) == 3.0 and asked == [] and not file.exists()


def test_a_device_on_a_cable_is_linked_and_not_noted(monkeypatch, tmp_path):
    look, asked, file = a_keeper(monkeypatch, tmp_path, there={"R5CT0000000"}, ready=("R5CT0000000",))
    assert look({"aim_serial": "R5CT0000000"}) == 3.0 and asked == ["R5CT0000000"] and not file.exists()
