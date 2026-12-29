import pytest


@pytest.fixture(autouse=True)
def _no_overlay_from_the_environment(monkeypatch):
    """A developer's IMPROVE_OVERLAY must not change test results."""
    monkeypatch.delenv("IMPROVE_OVERLAY", raising=False)
    monkeypatch.delenv("IMPROVE_OVERLAY_SHA256", raising=False)
