import pytest


@pytest.fixture(autouse=True)
def no_local_voice(monkeypatch):
    """No test reaches the voice model that may be running on this machine: the coach looks for it at a port nothing listens on."""
    monkeypatch.setenv("HOK_VOICE_URL", "http://127.0.0.1:9")
