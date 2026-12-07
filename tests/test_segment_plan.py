import asyncio
import base64
import copy
import json
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from aiohttp import web

from md2audio_segments import load_plan, preview_plan
from md2audio_speech import SpeechError, digest_bytes, require_ffmpeg
from test_external_speech import provider_config, speech_server, wav_bytes

CLI = Path(__file__).resolve().parents[1] / "md2audio.py"


def fixture_plan(directory, language="zh", *, flac=False):
    references = directory / "references"
    references.mkdir()
    clips = {number: wav_bytes(3 * 24000, number * 500, alternate=True) for number in (1, 2, 3)}
    segments = []
    for index, number in enumerate((1, 2, 1, 3)):
        path = references / f"ref-{number}.wav"
        path.write_bytes(clips[number])
        if flac and number == 3:
            converted = path.with_suffix(".flac")
            subprocess.run([require_ffmpeg(), "-loglevel", "error", "-i", str(path),
                            "-c:a", "flac", str(converted)], check=True)
            path = converted
        reference = {
            "mode": "icl" if number == 3 else "xvector",
            "audio_path": path.relative_to(directory).as_posix(),
            "sha256": digest_bytes(path.read_bytes()),
            "source_language": "en",
        }
        if number == 3:
            reference["text"] = "  Exact source: a different transcript.  "
        else:
            reference["text"] = "Do not send optional xvector text."
        start = index * 4000 + 1200
        segments.append({
            "id": f"c{index + 1:06}", "text": " **准确**\r\n\t  ",
            "reference": reference, "source": {
                "start_ms": start, "end_ms": start + 3500,
                "reference_start_ms": start + 100, "reference_end_ms": start + 3100,
            },
        })
    path = directory / "plan.json"
    data = {
        "schema": "md2audio.segment-plan.v1", "target_language": language,
        "provider": "local_hq", "authorization_ref": "synthetic-approval", "segments": segments,
    }
    path.write_text(json.dumps(data, ensure_ascii=False))
    return path, data, clips


async def cli(*arguments):
    process = await asyncio.create_subprocess_exec(
        sys.executable, str(CLI), *map(str, arguments),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate()
    return process.returncode, stdout.decode(), stderr.decode()


@pytest.mark.parametrize(("language", "label"), (("zh", "Chinese"), ("en", "English")))
def test_cli_exact_wire_out_of_order_audio_and_truncated_resume(tmp_path, monkeypatch, language, label):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    path, data, clips = fixture_plan(tmp_path, language, flac=language == "en")
    data["segments"][0]["speaker"] = data["segments"][1]["speaker"] = "deliberately wrong"
    path.write_text(json.dumps(data, ensure_ascii=False))
    config = tmp_path / "providers.toml"
    output = tmp_path / "out.mp3"
    output.write_bytes(b"previous output")
    hits = Counter()
    completed = []
    simultaneous = asyncio.Event()

    async def handle(request):
        assert request.headers["Authorization"] == "Bearer synthetic-token"
        body = await request.json()
        prefix, blob = body.pop("ref_audio").split(",", 1)
        assert prefix == "data:audio/wav;base64"
        wave = base64.b64decode(blob, validate=True)
        if language == "en" and wave not in clips.values():
            # The FLAC decoder may add a WAV header chunk. Compare the exact PCM samples.
            import io
            import wave as wav
            with wav.open(io.BytesIO(wave), "rb") as prepared:
                assert prepared.getparams()[:4] == (1, 2, 24000, 72000)
                assert prepared.readframes(72000) == clips[3][44:]
            number = 3
        else:
            number = {blob: number for number, blob in clips.items()}[wave]
        exact = {
            "model": "mock-model", "task_type": "Base", "input": data["segments"][0]["text"],
            "language": label, "response_format": "wav", "x_vector_only_mode": number != 3,
        }
        if number == 3:
            exact["ref_text"] = data["segments"][3]["reference"]["text"]
        assert body == exact
        hits[number] += 1
        if sum(hits.values()) >= 4:
            simultaneous.set()
        await asyncio.wait_for(simultaneous.wait(), 4)
        if number == 1:
            await asyncio.sleep(0.15)
        completed.append(number)
        headers = {"X-Model-Revision": "mock-1"}
        if number == 2 and hits[number] == 1:
            headers["x-Audio-Truncated"] = "true"
        return web.Response(body=wav_bytes(2400, number * 3000), content_type="audio/wav", headers=headers)

    async def run():
        async with speech_server(handle) as url:
            provider_config(config, url, "qwen3-tts-base")
            opts = ("--segment-plan", path, "--provider-config", config)
            code, stdout, err = await cli("plan", *opts, "--json")
            assert code == 0, err
            preview = json.loads(stdout)
            assert [item["cache"] for item in preview["segments"]] == ["pending"] * 4
            assert [item["id"] for item in preview["segments"]] == [x["id"] for x in data["segments"]]
            assert "Exact source" not in stdout and "准确" not in stdout
            assert hits == {}
            monkeypatch.setenv("MD2AUDIO_TEST_TOKEN", "synthetic-token")
            code, _, err = await cli("synth", *opts, "-o", output)
            assert code == 1 and "reported truncated audio" in err
            assert output.read_bytes() == b"previous output"
            assert hits == {1: 2, 2: 1, 3: 1}
            assert completed[-2:] == [1, 1]

            code, stdout, err = await cli("plan", *opts, "--json")
            assert code == 0, err
            assert [item["cache"] for item in json.loads(stdout)["segments"]] == ["hit", "pending", "hit", "hit"]
            code, _, err = await cli("synth", *opts, "-o", output, "--srt")
            assert code == 0, err
            assert hits == {1: 2, 2: 2, 3: 1}
            monkeypatch.delenv("MD2AUDIO_TEST_TOKEN")
            code, _, err = await cli("synth", *opts, "-o", output)
            assert code == 0, err
            assert hits == {1: 2, 2: 2, 3: 1}

    asyncio.run(run())
    decoded = subprocess.check_output([require_ffmpeg(), "-loglevel", "error", "-i", str(output),
                                       "-f", "s16le", "-"])
    samples = struct.unpack(f"<{len(decoded) // 2}h", decoded)
    assert len(samples) == 9600
    assert [round(samples[index] / 3000) for index in (1200, 3600, 6000, 8400)] == [1, 2, 1, 3]
    assert output.with_suffix(".srt").is_file()


def test_plan_changes_only_effective_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    path, data, _ = fixture_plan(tmp_path)
    config = tmp_path / "providers.toml"
    provider_config(config, "http://127.0.0.1:1", "qwen3-tts-base")

    def keys(change):
        modified = copy.deepcopy(data)
        change(modified, modified["segments"][0])
        path.write_text(json.dumps(modified, ensure_ascii=False))
        return [entry["request_key"] for entry in preview_plan(load_plan(path, config), use_cache=True)["segments"]]

    baseline = keys(lambda *_: None)
    assert keys(lambda _, turn: turn.update(speaker="another label")) == baseline
    assert keys(lambda _, turn: turn["reference"].update(text="ignored")) == baseline
    for change in (
        lambda _, turn: turn["source"].update(reference_start_ms=1301, reference_end_ms=4301),
        lambda _, turn: turn["reference"].update(mode="icl"),
        lambda _, turn: turn.update(text=turn["text"] + " "),
        lambda _, turn: turn["reference"].update(
            audio_path=data["segments"][1]["reference"]["audio_path"],
            sha256=data["segments"][1]["reference"]["sha256"],
        ),
    ):
        changed = keys(change)
        assert changed[0] != baseline[0] and changed[1:] == baseline[1:]
    assert all(a != b for a, b in zip(keys(lambda plan, _: plan.update(target_language="en")), baseline))
    assert all(a != b for a, b in zip(keys(lambda plan, _: plan.update(authorization_ref="other")), baseline))
    with config.open("a") as target:
        target.write('authorization_scope = "new-scope"\n')
    assert all(a != b for a, b in zip(keys(lambda *_: None), baseline))
    provider_config(config, "http://127.0.0.1:1", "qwen3-tts-base", revision="mock-2")
    assert all(a != b for a, b in zip(keys(lambda *_: None), baseline))


def test_plan_rejects_unsafe_or_unusable_references_before_synthesis(tmp_path):
    path, data, _ = fixture_plan(tmp_path)
    config = tmp_path / "providers.toml"
    provider_config(config, "http://127.0.0.1:1", "qwen3-tts-base")
    ref = tmp_path / data["segments"][0]["reference"]["audio_path"]
    alias = tmp_path / "alias.wav"
    alias.symlink_to(ref)
    short = tmp_path / "short.wav"
    short.write_bytes(wav_bytes(12000))
    silent = tmp_path / "silent.wav"
    silent.write_bytes(wav_bytes(3 * 24000, sample=0))
    oversized = tmp_path / "oversized.wav"
    junk = bytes(3_100_000)
    padded = ref.read_bytes() + b"JUNK" + struct.pack("<I", len(junk)) + junk
    oversized.write_bytes(padded[:4] + struct.pack("<I", len(padded) - 8) + padded[8:])

    tests = (
        (lambda plan, _: plan.pop("authorization_ref"), "authorization_ref"),
        (lambda plan, _: plan.update(target_language="fr"), "target_language"),
        (lambda _, turn: turn["source"].update(reference_start_ms=0), "inside"),
        (lambda _, turn: turn["source"].update(reference_end_ms=4309), "duration"),
        (lambda _, turn: turn["reference"].update(audio_path="../outside.wav"), "confined relative"),
        (lambda _, turn: turn["reference"].update(audio_path="alias.wav"), "Cannot open"),
        (lambda _, turn: turn["reference"].update(sha256="a" * 64), "declared sha256"),
        (lambda _, turn: turn["reference"].update(sha256="A" * 64), "lowercase"),
        (lambda _, turn: turn["reference"].update(mode="icl", text=None), "Original reference text"),
        (lambda _, turn: turn["reference"].update(audio_path="short.wav", sha256=digest_bytes(short.read_bytes())),
         "3–15 seconds"),
        (lambda _, turn: turn["reference"].update(audio_path="silent.wav", sha256=digest_bytes(silent.read_bytes())),
         "no usable signal"),
        (lambda _, turn: turn["reference"].update(
            audio_path="oversized.wav", sha256=digest_bytes(oversized.read_bytes())),
         "encoded request size"),
        (lambda _, turn: turn.update(text="字" * 501), "500 characters"),
        (lambda _, turn: turn.update(text="Speech\x1f"), "unsupported control"),
        (lambda _, turn: turn["reference"].update(mode="icl", text="字" * 501), "500 characters"),
        (lambda _, turn: turn["reference"].update(mode="icl", text="Original\x0b"), "unsupported control"),
    )
    for change, expected in tests:
        modified = copy.deepcopy(data)
        change(modified, modified["segments"][0])
        path.write_text(json.dumps(modified))
        with pytest.raises(SpeechError, match=expected):
            preview_plan(load_plan(path, config), use_cache=False)
