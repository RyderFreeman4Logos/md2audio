"""Offline dialogue scheduling, independent checkpoints and CLI prewarming."""

import json
import subprocess
import sys
import threading
import time
from itertools import pairwise
from pathlib import Path
from typing import ClassVar

import pytest

import md2audio


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("MD2AUDIO_EDGE_CONCURRENCY", "2")
    monkeypatch.setattr(md2audio, "fetch_voices", lambda: pytest.fail("Unexpected voice lookup"))
    monkeypatch.setattr(md2audio, "synthesize_dialogue_segment", lambda *_: pytest.fail("Unexpected Edge call"))


def segment(text: str) -> tuple[bytes, list[dict]]:
    return text.encode(), [{"offset": 0, "duration": len(text), "text": text}]


def render(path: Path, *texts: str) -> list[dict]:
    turns = [md2audio.DialogueTurn("Host", text) for text in texts]
    return md2audio.synthesize_dialogue(turns, {"Host": "voice-a"}, 1.0, path)


def test_out_of_order_turn_survives_failure_and_corrupt_timing_is_repaired(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    output = tmp_path / "out.mp3"
    output.write_bytes(b"previous")
    calls = []
    second_ready = threading.Event()

    def fake(text: str, *_: object) -> tuple[bytes, list[dict]]:
        calls.append(text)
        if text == "one" and calls.count(text) == 1:
            assert second_ready.wait(5)
            raise ValueError("interrupted")
        if text == "two":
            second_ready.set()
        return segment(text)

    monkeypatch.setattr(md2audio, "synthesize_dialogue_segment", fake)
    with pytest.raises(RuntimeError, match="turn 1.*interrupted"):
        render(output, "one", "two")
    assert output.read_bytes() == b"previous"
    assert second_ready.is_set()
    boundaries = render(output, "one", "two", "one")
    assert sorted(calls) == ["one", "one", "two"]
    assert output.read_bytes() == b"onetwoone"
    assert [b["offset"] for b in boundaries] == [0, 3, 6]
    for path in md2audio._dialogue_cache_dir().glob("*.json"):
        data = json.loads(path.read_text())
        if data["boundaries"][0]["text"] == "two":
            data["boundaries"] = [{"offset": "oops"}]
            path.write_text(json.dumps(data))
    calls.clear()
    monkeypatch.setenv("MD2AUDIO_EDGE_CONCURRENCY", "1")
    assert render(output, "one", "two", "one") == boundaries
    assert calls == ["two"]


def test_prewarmer_requires_working_cache_and_reuses_pinned_voices(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    doc = tmp_path / "turns.md"
    config = tmp_path / "voices.toml"
    doc.write_text("**Host:** Hi\n**Host:** Hi")
    config.write_text('[speakers.Host]\nvoice="voice-a"\n[speakers.Guest]\nvoice="voice-b"')
    out = tmp_path / "batch.mp3"
    argv = ["md2audio", "synth", "--edge-prewarm", "--multi-speaker", "--speaker-config",
            str(config), "--no-strip", "-o", str(out), str(doc)]
    monkeypatch.setattr(sys, "argv", argv)
    calls = []

    def fake(text: str, voice: str, *_: object) -> tuple[bytes, list[dict]]:
        calls.append((text, voice))
        return segment(text)

    monkeypatch.setattr(md2audio, "synthesize_dialogue_segment", fake)
    md2audio.main()
    assert out.read_bytes() == b"HiHi"
    monkeypatch.setattr(md2audio, "fetch_voices", lambda: [{"ShortName": "voice-a"}])
    argv.remove("--edge-prewarm")
    with pytest.warns(UserWarning, match="unused"):
        md2audio.main()
    assert calls == [("Hi", "voice-a")]
    argv.append("--edge-prewarm")
    monkeypatch.setattr(md2audio, "_prepare_dialogue_cache_dir", lambda *_: None)
    with pytest.raises(SystemExit) as failed:
        md2audio.main()
    assert failed.value.code == 1 and calls == [("Hi", "voice-a")]


@pytest.mark.parametrize("extra", [["--no-cache"], ["--srt"], ["--provider-config", "x"],
                                   ["--verify"], ["--video"], ["--local-tts"]])
def test_prewarmer_rejects_incompatible_modes(monkeypatch: pytest.MonkeyPatch, extra: list[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["md2audio", "synth", "--edge-prewarm", "--multi-speaker",
                                      "--speaker-config", "x", "--no-strip", "-o", "out", "doc", *extra])
    with pytest.raises(SystemExit) as error:
        md2audio.main()
    assert error.value.code == 2


def test_throttle_is_shared_and_recovers_after_three_serial_turns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    class Throttled(Exception):
        status = 429
        headers: ClassVar = {"Retry-After": "11"}

    starts = []
    now = 101.0

    def advance(seconds: float) -> None:
        nonlocal now
        now += seconds

    def fake(text: str, *_: object) -> tuple[bytes, list[dict]]:
        starts.append(now)
        if len(starts) == 1:
            raise Throttled()
        if len(starts) == 2:
            return b"", []
        return segment(text)

    monkeypatch.setattr(md2audio, "synthesize_dialogue_segment", fake)
    monkeypatch.setattr(time, "time", lambda: now)
    monkeypatch.setattr(md2audio.EdgePacer, "pause", lambda _, delay: advance(delay))
    for i in range(5):
        render(tmp_path / "out.mp3", str(i))
    assert starts == [101.0, 112.0, 117.0, 120.0, 123.0, 126.0, 127.5]


def test_cross_process_slots_and_start_pacing() -> None:
    # Start three processes together. The first two hold their slots long enough
    # that an unbounded third worker would enter before the first had finished.
    program = """
import time
from md2audio_pacing import EdgePacer
with EdgePacer().attempt():
    start = time.time()
    time.sleep(3.4)
    print(start, time.time())
"""
    procs = [subprocess.Popen([sys.executable, "-B", "-c", program], text=True, stdout=subprocess.PIPE)
             for _ in range(3)]
    try:
        windows = sorted(tuple(map(float, p.communicate(timeout=15)[0].split())) for p in procs)
        assert all(p.returncode == 0 for p in procs)
        assert windows[1][0] < windows[0][1] <= windows[2][0]
        assert all(b[0] - a[0] >= 1.45 for a, b in pairwise(windows))
    finally:
        for process in procs:
            if process.poll() is None:
                process.kill()
            process.wait()


@pytest.mark.parametrize("concurrency,prewarm", [("1", True), ("2", False)])
def test_cache_failure_refuses_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, concurrency: str, prewarm: bool,
) -> None:
    monkeypatch.setenv("MD2AUDIO_EDGE_CONCURRENCY", concurrency)
    out = tmp_path / "out.mp3"
    out.write_bytes(b"previous")

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError("cache full")

    monkeypatch.setattr(md2audio, "_write_cached_dialogue_turn", fail)
    monkeypatch.setattr(md2audio, "synthesize_dialogue_segment", lambda text, *_: segment(text))
    with pytest.raises(RuntimeError, match="checkpoint turn 1"):
        md2audio.synthesize_dialogue([md2audio.DialogueTurn("Host", "one")],
                                    {"Host": "voice-a"}, 1.0, out, require_cache=prewarm)
    assert out.read_bytes() == b"previous"


def test_abrupt_exit_releases_slots_and_preserves_checkpoints(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    out = tmp_path / "out.mp3"
    out.write_bytes(b"previous")
    program = """
import os, sys, time
from pathlib import Path
import md2audio

def interrupt(text, *_):
    if text == "one":
        return b"one", [{"offset": 0, "duration": 3, "text": text}]
    while not list(md2audio._dialogue_cache_dir().glob("*.json")):
        time.sleep(0.01)
    os._exit(37)

md2audio.synthesize_dialogue_segment = interrupt
turns = [md2audio.DialogueTurn("Host", text) for text in ("one", "two")]
md2audio.synthesize_dialogue(turns, {"Host": "voice-a"}, 1.0, Path(sys.argv[1]))
"""
    interrupted = subprocess.run([sys.executable, "-B", "-c", program, str(out)], timeout=10, check=False)
    assert interrupted.returncode == 37
    assert out.read_bytes() == b"previous"
    calls = []

    def fake(text: str, *_: object) -> tuple[bytes, list[dict]]:
        calls.append(text)
        return segment(text)

    monkeypatch.setattr(md2audio, "synthesize_dialogue_segment", fake)
    render(out, "one", "two")
    assert calls == ["two"]
    assert out.read_bytes() == b"onetwo"


def test_invalid_concurrency_rejected_before_synthesis(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv("MD2AUDIO_EDGE_CONCURRENCY", "4")
    with pytest.raises(RuntimeError, match="must be 1 or 2"):
        render(tmp_path / "out.mp3", "one")


@pytest.mark.parametrize("status", [401, 403])
def test_access_refusal_does_not_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: int,
) -> None:
    class Refusal(Exception):
        pass

    calls = []

    def denied(*_: object) -> None:
        calls.append(1)
        error = Refusal("upstream 500 entry denied")
        error.status = status
        raise error

    monkeypatch.setattr(md2audio, "synthesize_dialogue_segment", denied)
    with pytest.raises(RuntimeError, match="entry denied"):
        render(tmp_path / "out.mp3", "one")
    assert calls == [1]


def test_retry_after_persists_across_processes(tmp_path: Path) -> None:
    program = """
from md2audio_pacing import EdgePacer
EdgePacer().cooldown(600)
"""
    subprocess.run([sys.executable, "-B", "-c", program], timeout=10, check=True)
    with pytest.raises(RuntimeError, match="resume later"):
        render(tmp_path / "out.mp3", "one")
    assert not (tmp_path / "out.mp3").exists()


def test_rejected_duplicate_cannot_start_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    class Forbidden(Exception):
        status = 403

    calls = []

    def denied(*_: object) -> None:
        calls.append(1)
        raise Forbidden("Edge refused")

    monkeypatch.setattr(md2audio, "synthesize_dialogue_segment", denied)
    with pytest.raises(RuntimeError, match="Edge refused"):
        render(tmp_path / "out.mp3", "same", "same")
    assert calls == [1]


def test_interrupt_cancels_waiters_before_pool_shutdown(tmp_path: Path) -> None:
    # Simulate Ctrl-C in the main thread with both a pending retry and a
    # second turn blocked by its cooldown. Bound the subprocess to catch hangs.
    program = """
import sys, threading
from pathlib import Path
import md2audio, md2audio_pacing
started = threading.Event()

class Throttled(Exception):
    status = 429
    headers = {"Retry-After": "60"}

def throttled(*_):
    started.set()
    raise Throttled()

def interrupt(*args, **kwargs):
    assert started.wait(2)
    raise KeyboardInterrupt

md2audio.synthesize_dialogue_segment = throttled
md2audio_pacing.wait = interrupt
turns = [md2audio.DialogueTurn("Host", text) for text in ("one", "two")]
try:
    md2audio.synthesize_dialogue(turns, {"Host": "voice-a"}, 1.0, Path(sys.argv[1]))
except KeyboardInterrupt:
    sys.exit(0)
sys.exit(1)
"""
    out = tmp_path / "out.mp3"
    subprocess.run([sys.executable, "-B", "-c", program, str(out)], timeout=6, check=True)
    assert not out.exists()


@pytest.mark.parametrize("damaged", [
    b"", b"{", b"\xff", b"42", b"null", b"[]", b"{}",
    b'{"next_start": null, "recovery_turns": 0}',
    b'{"next_start": "bad", "recovery_turns": 0}',
    b'{"next_start": 1e100, "recovery_turns": 0}',
    b'{"next_start": 1798502458000, "recovery_turns": 0}',
    b'{"next_start": NaN, "recovery_turns": 0}',
    b'{"next_start": Infinity, "recovery_turns": 0}',
    b'{"next_start": false, "recovery_turns": 0}',
    b'{"next_start": 0, "recovery_turns": true}',
    b'{"next_start": 0, "recovery_turns": "3"}',
    b'{"next_start": 0, "recovery_turns": -1}',
    b'{"next_start": 0, "recovery_turns": 4}',
    b'{"next_start": 0, "recovery_turns": 1, "unexpected": true}',
])
def test_corrupt_schedule_resumes_after_one_shared_cooldown(
    monkeypatch: pytest.MonkeyPatch, damaged: bytes,
) -> None:
    pacer = md2audio.EdgePacer()
    state = pacer.root / "pacing.json"
    state.write_bytes(damaged)
    now = 1000.0
    waits = []

    def advance(delay: float) -> None:
        nonlocal now
        if delay:
            waits.append(delay)
            assert len(waits) == 1
            assert json.loads(state.read_text()) == {"next_start": 1005, "recovery_turns": 3}
            now += delay

    monkeypatch.setattr(time, "time", lambda: now)
    monkeypatch.setattr(pacer, "pause", advance)
    with pacer.attempt() as recovering:
        assert recovering
    assert waits == [5]
    assert json.loads(state.read_text()) == {"next_start": 1008, "recovery_turns": 3}


@pytest.mark.parametrize("deadline,corrupt", [
    pytest.param(1700, '"invalid", "unknown": 42', id="unknown-field"),
    pytest.param(253402300799, "9" * 5000, id="latest-http-date"),
    pytest.param(1000 + 999_999_999_999, "9" * 5000, id="largest-delta-seconds"),
])
def test_repair_preserves_existing_retry_after(
    monkeypatch: pytest.MonkeyPatch, deadline: int, corrupt: str,
) -> None:
    pacer = md2audio.EdgePacer()
    state = pacer.root / "pacing.json"
    state.write_text(f'{{"next_start": {deadline}, "recovery_turns": {corrupt}}}')
    monkeypatch.setattr(time, "time", lambda: 1000)
    monkeypatch.setattr(pacer, "pause", lambda delay: pytest.fail("Lost existing cooldown"))
    with pytest.raises(RuntimeError, match="resume later"), pacer.attempt():
        pytest.fail("Admitted before upstream cooldown ended")
    assert json.loads(state.read_text()) == {"next_start": deadline, "recovery_turns": 3}


def test_schedule_io_errors_propagate_without_replacing_valid_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pacer = md2audio.EdgePacer()
    state = pacer.root / "pacing.json"
    state.mkdir()
    with pytest.raises(IsADirectoryError):
        pacer.cooldown(30)
    state.rmdir()
    pacer.cooldown(30)
    saved = state.read_bytes()

    def failure(_: int) -> None:
        raise OSError("sync failed")

    monkeypatch.setattr("os.fsync", failure)
    with pytest.raises(OSError, match="sync failed"):
        pacer.cooldown(60)
    assert state.read_bytes() == saved
