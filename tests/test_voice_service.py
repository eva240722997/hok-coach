"""The voice program's own door (`tools/qwen_voice.py`): who is let in, and how it waits. No model is loaded here."""

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "tools" / "qwen_voice.py"


@pytest.fixture
def Q():
    spec = importlib.util.spec_from_file_location("qwen_voice", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ask(url: str, body: dict | bytes | None = None, **headers) -> tuple[int, dict]:
    data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
    headers = ({"Content-Type": "application/json"} if isinstance(body, dict) else {}) | headers
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=5) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_the_home_network_is_near_and_the_internet_is_not(Q):
    for address in ("127.0.0.1", "10.1.2.3", "192.168.1.38", "::ffff:192.168.1.38", "fe80::1c2b%en0", "::1", "fd12:3456::9"):
        assert Q.near(address), address
    for address in ("8.8.8.8", "::ffff:8.8.8.8", "2001:4860:4860::8888", "not an address", ""):
        assert not Q.near(address), address
    for host in ("localhost", "study-mac.local", "192.168.1.97", "[fe80::1c2b%25en0]", "127.0.0.1"):
        assert Q.named_here(host), host
    for host in ("evil.example", "8.8.8.8", "local", ""):
        assert not Q.named_here(host), host  # a site's name that was merely pointed at this machine


def test_on_the_home_network_it_waits_without_the_model_and_lets_no_web_page_in(Q, tmp_path):
    (tmp_path / "me.wav").write_bytes(b"RIFF")
    begun = []
    Q.Routes.folder, Q.Routes.lan = tmp_path, True
    Q.Routes.begin = staticmethod(lambda: begun.append(1))
    Q.state.update(standby=True, note="待命")
    server = Q.Lan(("::", 0), Q.Routes)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"  # an IPv4 caller, through the socket of both families
    try:
        assert not server.verify_request(None, ("2001:4860:4860::8888", 5, 0, 0)) and server.verify_request(None, ("::ffff:192.168.1.38", 5, 0, 0))  # the internet is hung up on unread
        status, said = ask(url + "/voices")
        assert status == 200 and said["standby"] and not said["loaded"] and not said["ready"] and said["voices"] == [{"id": "me", "name": "me"}]
        assert ask(url + "/voices", Origin="http://192.168.1.38:8791")[0] == 403  # a web page, even one of the house
        assert ask(url + "/voices", Host="evil.example")[0] == 403
        assert ask(url + "/say", b"text=hi")[0] == 403  # what a page's form could send
        assert ask(url + "/say", b'{"text":', **{"Content-Type": "application/json"})[0] == 400
        assert ask(url + "/say", b"[1]", **{"Content-Type": "application/json"})[0] == 400
        assert ask(url + "/say", {"text": "hi", "clip": "***"})[0] == 400
        assert ask(url + "/say", {"text": "回城"}) == (503, {"message": "语音模型在待命，还没启动"})
        assert ask(url + "/say", b"x" * (Q.BODY_MAX + 1), **{"Content-Type": "application/json"})[0] == 413
        assert begun == [] and ask(url + "/start", {})[0] == 200 and begun == [1]
        Q.Routes.lan = False  # without --lan the same caller by another name than this machine's is not let in
        assert ask(url + "/voices", Host="192.168.1.97:8793")[0] == 403 and ask(url + "/voices")[0] == 200
    finally:
        server.shutdown()
        server.server_close()
