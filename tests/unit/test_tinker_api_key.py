import logging
import os
from pathlib import Path

import pytest

from art.tinker.backend import TinkerBackend
from art.tinker_native.backend import TinkerNativeBackend


@pytest.mark.parametrize("backend", [TinkerBackend, TinkerNativeBackend])
def test_explicit_api_key_is_applied_without_logging(
    backend: type[TinkerBackend] | type[TinkerNativeBackend],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    previous = "previous-test-credential"
    override = "replacement-test-credential"
    monkeypatch.setenv("TINKER_API_KEY", previous)

    with caplog.at_level(logging.DEBUG):
        backend(tinker_api_key=override, path=str(tmp_path))

    assert os.environ["TINKER_API_KEY"] == override
    captured = capsys.readouterr()
    for output in (captured.out, captured.err, caplog.text):
        assert previous not in output
        assert override not in output
