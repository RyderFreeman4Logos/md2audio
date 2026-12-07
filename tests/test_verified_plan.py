import asyncio
import json
import struct
import subprocess
import sys
from collections import Counter

from aiohttp import web

import md2audio
import md2audio_verification as verifier
from md2audio_speech import digest_bytes, digest_file, require_ffmpeg
from test_external_speech import provider_config, speech_server, wav_bytes
from test_segment_plan import fixture_plan
from test_verification import config_file


def invoke(monkeypatch, *args):
    def run():
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", ["md2audio", *map(str, args)])
            try:
                md2audio.main()
            except SystemExit as exc:
                return exc.code
        return 0

    return asyncio.to_thread(run)


def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("MD2AUDIO_TEST_TOKEN", "synthetic-tts")
    monkeypatch.setenv("SYNTHETIC_ASR_KEY", "synthetic-asr")
    plan, fixture, clips = fixture_plan(tmp_path)
    fixture["segments"] = fixture["segments"][:3]
    for index, segment in enumerate(fixture["segments"], 1):
        segment["text"] = f" 原样字词第{index}句。  "
    plan.write_text(json.dumps(fixture, ensure_ascii=False))
    providers = tmp_path / "providers.toml"
    config = config_file(tmp_path, 'api_key_env = "SYNTHETIC_ASR_KEY"\n')
    config.write_text(config.read_text().replace("= 2\n", "= 20\n").replace("= 4\n", "= 100\n")
                      .replace("= 30\n", "= 100\n").replace("= 40\n", "= 100\n"))
    report = tmp_path / "private.json"
    output = tmp_path / "verified.mp3"
    common = ("--segment-plan", plan, "--provider-config", providers, "-o", output,
              "--verification-config", config, "--verification-report", report)
    return fixture, clips, providers, output, report, common


def test_cli_selective_regeneration_429_restart_and_report_validation(tmp_path, monkeypatch, capsys):
    fixture, clips, providers, output, path, common = setup(tmp_path, monkeypatch)
    first, second, third = (item["text"] for item in fixture["segments"])
    tts_calls = []
    asr_calls = []
    counts = Counter()
    clock = [10_000.]
    monkeypatch.setattr(verifier.time, "time", lambda: clock[0])

    async def handle(request):
        assert request.headers["Authorization"] == "Bearer synthetic-tts"
        body = await request.json()
        text = body["input"]
        assert text in (first, second, third)
        assert body["language"] == "Chinese" and body["task_type"] == "Base"
        tts_calls.append(body)
        counts[text] += 1
        number = {first: 1, second: 2 if counts[text] == 1 else 4, third: 3}[text]
        return web.Response(body=wav_bytes(4800, sample=number * 2000), content_type="audio/wav",
                            headers={"X-Model-Revision": "mock-1"})

    def post(audio, language, token):
        assert audio not in clips.values()
        assert language == "zh" and token == "synthetic-asr"
        number = int.from_bytes(audio[44:46], "little") // 2000
        asr_calls.append(number)
        if number == 4 and asr_calls.count(4) == 1:
            return 429, {"retry-after": "2"}, None
        heard = {1: first, 2: "省略了一段", 3: third, 4: second}[number]
        return 200, {"x-model-revision": "synthetic-whisper"}, {
            "text": heard.strip(), "duration": .2,
            "segments": [{"start": 0, "end": .2, "no_speech_prob": .01}],
        }

    monkeypatch.setattr(verifier, "_transcribe", post)

    async def run():
        async with speech_server(handle) as url:
            provider_config(providers, url, "qwen3-tts-base")
            args = ("synth", *common, "--verify", "--free-tier-only")
            assert await invoke(monkeypatch, *args) == 4
            deferred = json.loads(path.read_bytes())
            assert deferred["status"] == "deferred" and deferred["resume_after_unix"] == 10_002
            assert deferred["segments"][1]["candidates"][1]["status"] == "pending_asr"
            assert deferred["segments"][2]["status"] == "pending"
            assert deferred["output"] is None and not output.exists()
            assert counts == {first: 1, second: 2, third: 1}
            assert [body for body in tts_calls if body["input"] == second][0] == [
                body for body in tts_calls if body["input"] == second
            ][1]

            monkeypatch.delenv("MD2AUDIO_TEST_TOKEN")
            clock[0] += 3
            assert await invoke(monkeypatch, *args) == 0
            raw = path.read_bytes()
            report = json.loads(raw)
            assert "synthetic-asr" not in raw.decode() and "synthetic-tts" not in raw.decode()
            assert path.stat().st_mode & 0o777 == 0o600
            assert report["status"] == "verified_asr_consistent" and report["output"]["sha256"] == digest_file(output)
            assert report["budget"]["requests"] == 5 and report["budget"]["estimated_billed_audio_seconds"] == 50
            assert report["segments"][1]["selected_attempt"] == 1
            assert [(item["id"], item["expected_text"], item["text_sha256"])
                    for item in report["segments"]] == [
                (item["id"], item["text"], digest_bytes(item["text"].encode())) for item in fixture["segments"]
            ]
            assert asr_calls == [1, 2, 4, 4, 3]
            assert counts == {first: 1, second: 2, third: 1}
            monkeypatch.delenv("SYNTHETIC_ASR_KEY")
            assert await invoke(monkeypatch, "verify-report", *common) == 0

            def change_report(change):
                changed = json.loads(raw)
                change(changed)
                path.write_text(json.dumps(changed))

            for change in (
                lambda report: report["segments"].reverse(),
                lambda report: report["segments"].pop(),
                lambda report: report["segments"][1].update(selected_audio_sha256="0" * 64),
                lambda report: report["segments"][0]["candidates"][0].update(heard_text="其他"),
                lambda report: report.update(text_sha256="0" * 64),
            ):
                change_report(change)
                assert await invoke(monkeypatch, "verify-report", *common) == 1

            path.write_bytes(raw)
            good = output.read_bytes()
            output.write_bytes(good[:-10])
            assert await invoke(monkeypatch, "verify-report", *common) == 1
            assert await invoke(monkeypatch, *args) == 1
            assert output.read_bytes() == good[:-10] and path.read_bytes() == raw

            # Rebind metadata-only edits without invalidating cached lexical evidence.
            output.write_bytes(good)
            plan_path = common[1]
            fixture["segments"][0]["speaker_label"] = "metadata only"
            plan_path.write_text(json.dumps(fixture))
            assert await invoke(monkeypatch, "verify-report", *common) == 1
            original_inode = output.stat().st_ino
            assert await invoke(monkeypatch, *args, "--verify-offline") == 0
            rebound = json.loads(path.read_bytes())
            assert rebound["plan_sha256"] == report["plan_sha256"]
            assert rebound["plan_file_sha256"] == digest_file(plan_path) != report["plan_file_sha256"]
            assert output.stat().st_ino == original_inode and output.read_bytes() == good
            assert await invoke(monkeypatch, "verify-report", *common) == 0
            assert counts == {first: 1, second: 2, third: 1} and asr_calls == [1, 2, 4, 4, 3]

    asyncio.run(run())
    decoded = subprocess.check_output([require_ffmpeg(), "-loglevel", "error", "-i", str(output), "-f", "s16le", "-"])
    assert len(decoded) == 3 * 4800 * 2
    assert [round(struct.unpack_from("<h", decoded, i * 2)[0] / 2000) for i in (2400, 7200, 12000)] == [1, 4, 3]
    assert "verified_asr_consistent" in capsys.readouterr().out


def test_strict_failure_unresolved_and_no_cache(tmp_path, monkeypatch):
    fixture, clips, providers, output, path, common = setup(tmp_path, monkeypatch)
    calls = []
    echo = [False]

    async def handle(request):
        body = await request.json()
        calls.append(body["input"])
        audio = clips[1] if echo[0] else wav_bytes(4800)
        return web.Response(body=audio, content_type="audio/wav")

    def post(audio, language, token):
        assert audio not in clips.values()
        return 200, {}, {"text": "unresolved"}

    monkeypatch.setattr(verifier, "_transcribe", post)

    async def run():
        async with speech_server(handle) as url:
            provider_config(providers, url, "qwen3-tts-base")
            args = ("synth", *common, "--verify", "--free-tier-only", "--no-cache",
                    "--max-verification-retries", 0)
            output.write_bytes(b"previous output")
            assert await invoke(monkeypatch, *args) == 1
            assert output.read_bytes() == b"previous output" and not path.exists()
            assert calls == []
            output.unlink()

            protected = tmp_path / "ordinary.json"
            protected.write_text("{}")
            path.symlink_to(protected)
            assert await invoke(monkeypatch, *args) == 1
            assert protected.read_text() == "{}" and calls == []
            path.unlink()

            assert await invoke(monkeypatch, *args) == 3
            report = json.loads(path.read_bytes())
            assert report["status"] == "unresolved" and report["output"] is None and not output.exists()
            assert [segment["status"] for segment in report["segments"]] == ["unresolved"] * 3
            assert report["budget"]["requests"] == 3
            assert not (tmp_path / "cache/md2audio/external-speech-v1").exists()
            echo[0] = True
            assert await invoke(monkeypatch, *args) == 1
            report = json.loads(path.read_bytes())
            assert report["status"] == "failed" and report["reason"] == "Synthesized candidate matches an original reference"
            assert report["budget"]["requests"] == 3
            assert len(calls) == 6

    asyncio.run(run())


def test_process_death_after_mp3_link_recovers_offline_without_replacing_output(tmp_path, monkeypatch):
    fixture, _, providers, output, path, common = setup(tmp_path, monkeypatch)
    calls = []

    async def handle(request):
        body = await request.json()
        calls.append(body["input"])
        index = [item["text"] for item in fixture["segments"]].index(body["input"])
        return web.Response(body=wav_bytes(4800, sample=(index + 1) * 2000), content_type="audio/wav")

    child = """
import os
import sys
import md2audio
import md2audio_verified_plan as integration
import md2audio_verification as verifier

def crash(path, report, *, replace_previous):
    assert report["status"] == "verified_asr_consistent"
    assert integration.digest_file(integration.Path(report["destination"])) == report["output"]["sha256"]
    assert not path.exists()
    os._exit(91)

integration._write_report = crash
verifier._transcribe = lambda wav, language, key: (
    200, {}, {"text": f"原样字词第{int.from_bytes(wav[44:46], 'little') // 2000}句。"}
)
md2audio.main()
"""

    async def run():
        async with speech_server(handle) as url:
            provider_config(providers, url, "qwen3-tts-base")
            args = ("synth", *common, "--verify", "--free-tier-only")
            process = await asyncio.create_subprocess_exec(sys.executable, "-c", child, *map(str, args))
            assert await asyncio.wait_for(process.wait(), 15) == 91
            assert len(calls) == 3 and output.exists() and not path.exists()
            before = output.stat().st_ino, output.read_bytes()
            monkeypatch.delenv("MD2AUDIO_TEST_TOKEN")
            monkeypatch.delenv("SYNTHETIC_ASR_KEY")

            def forbidden(*args):
                raise AssertionError("Offline recovery must not call Groq")

            monkeypatch.setattr(verifier, "_transcribe", forbidden)
            assert await invoke(monkeypatch, "verify-report", *common) == 1
            assert await invoke(monkeypatch, *args, "--verify-offline") == 0
            assert await invoke(monkeypatch, "verify-report", *common) == 0
            report = json.loads(path.read_bytes())
            assert report["output"]["sha256"] == digest_bytes(before[1])
            assert report["budget"]["requests"] == 3
            assert before == (output.stat().st_ino, output.read_bytes()) and len(calls) == 3

            # An established result is protected when approved text changes.
            plan_path = common[1]
            fixture["segments"][0]["text"] = "New explicitly different speech."
            plan_path.write_text(json.dumps(fixture))
            assert await invoke(monkeypatch, *args, "--verify-offline") == 1
            assert before == (output.stat().st_ino, output.read_bytes())
            assert json.loads(path.read_bytes()) == report

    asyncio.run(run())
