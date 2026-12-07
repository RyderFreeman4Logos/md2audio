import asyncio
import io
import json
import wave
from contextlib import asynccontextmanager

import pytest
from aiohttp import web

from md2audio_speech import (
    SpeechError,
    assemble_audio,
    load_providers,
    preset_request,
    require_ffmpeg,
    synthesize_requests,
)


def wav_bytes(frames=240, sample=1000, rate=24000):
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", ""))
        stream.writeframes(sample.to_bytes(2, "little", signed=True) * frames)
    return output.getvalue()


@asynccontextmanager
async def speech_server(handler):
    application = web.Application()
    application.router.add_post("/v1/audio/speech", handler)
    runner = web.AppRunner(application)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0, backlog=256)
    await site.start()
    try:
        yield f"http://127.0.0.1:{runner.addresses[0][1]}"
    finally:
        await runner.cleanup()


def provider_config(path, url, profile="preset", revision="mock-1", timeout=10):
    path.write_text(
        '[providers.local_hq]\n'
        f'base_url = "{url}"\nprofile = "{profile}"\n'
        f'model = "mock-model"\nmodel_revision = "{revision}"\n'
        f'bearer_token_env = "MD2AUDIO_TEST_TOKEN"\ntimeout_seconds = {timeout}\n'
    )
    return load_providers(path)["local_hq"]


def test_all_pending_requests_reach_server_owned_queue(tmp_path, monkeypatch):
    monkeypatch.setenv("MD2AUDIO_TEST_TOKEN", "synthetic-token")

    async def run():
        count = 100
        all_offered = asyncio.Event()
        workers = asyncio.Semaphore(3)
        offered, finished = [], []
        active = peak = 0

        async def handle(request):
            nonlocal active, peak
            data = await request.json()
            index = int(data["input"].split("-")[-1])
            assert data == {"model": "mock-model", "input": f"句子-{index}",
                            "voice": "test-voice", "response_format": "wav"}
            assert request.headers["Authorization"] == "Bearer synthetic-token"
            offered.append(index)
            if len(offered) == count:
                all_offered.set()
            await asyncio.wait_for(all_offered.wait(), 5)
            async with workers:
                active += 1
                peak = max(active, peak)
                await asyncio.sleep(0.002 if index != 0 else 0.03)
                active -= 1
                finished.append(index)
                return web.Response(body=wav_bytes(240 + index), content_type="audio/wav")

        async with speech_server(handle) as url:
            provider = provider_config(tmp_path / "providers.toml", url)
            turns = [preset_request(provider, f"句子-{index}", "test-voice", 1) for index in range(count)]
            requests = {turn.key: turn for turn in turns}
            cache = tmp_path / "cache"
            result = await synthesize_requests(requests, tmp_path, cache)
            assert sorted(offered) == list(range(count))
            assert peak == 3 and finished != offered
            assert [result[turn.key].frames for turn in turns] == list(range(240, 340))
            monkeypatch.delenv("MD2AUDIO_TEST_TOKEN")
            assert await synthesize_requests(requests, tmp_path, cache) == result
            assert len(offered) == count

    asyncio.run(run())


def test_overload_retry_partial_resume_and_ordered_publication(tmp_path, monkeypatch):
    monkeypatch.setenv("MD2AUDIO_TEST_TOKEN", "synthetic-token")
    monkeypatch.setattr("md2audio_speech.random.uniform", lambda *args: 0)

    async def run():
        attempts = {}
        bad = True

        async def handle(request):
            text = (await request.json())["input"]
            attempts[text] = attempts.get(text, 0) + 1
            if text == "First" and attempts[text] == 1:
                return web.Response(status=429, headers={"Retry-After": "0"})
            if text == "Second" and bad:
                return web.Response(status=503, headers={"Retry-After": "120"})
            frames = 480 if text == "First" else 240
            return web.Response(body=wav_bytes(frames), content_type="audio/wav")

        async with speech_server(handle) as url:
            provider = provider_config(tmp_path / "providers.toml", url)
            turns = [preset_request(provider, text, "test-voice", 1) for text in ("First", "Second")]
            requests = {turn.key: turn for turn in turns}
            cache = tmp_path / "cache"
            with pytest.raises(SpeechError, match="overloaded \\(HTTP 503\\)"):
                await synthesize_requests(requests, tmp_path, cache)
            assert attempts == {"First": 2, "Second": 1}
            assert len(list(cache.glob("*.json"))) == 1
            bad = False
            result = await synthesize_requests(requests, tmp_path, cache)
            assert attempts == {"First": 2, "Second": 2}
            output = tmp_path / "out.mp3"
            items = [(turn.fields["input"], result[turn.key], None) for turn in turns]
            bounds = assemble_audio(items, output, tmp_path, require_ffmpeg())
            assert bounds == [
                {"text": "First", "offset": 0, "duration": 200000},
                {"text": "Second", "offset": 200000, "duration": 100000},
            ]
            assert output.stat().st_size > 0
            receipts = [json.loads(path.read_bytes()) for path in cache.glob("*.json")]
            assert {entry["identity"]["model_revision"] for entry in receipts} == {"mock-1"}
            assert not any("synthetic-token" in str(entry) for entry in receipts)

    asyncio.run(run())


def test_reference_speaker_keeps_exact_icl_text_and_checks_revision(tmp_path, monkeypatch):
    import base64
    from types import SimpleNamespace

    from md2audio_reference import load_speaker_bindings, speaker_requests
    from md2audio_speech import digest_bytes

    monkeypatch.setenv("MD2AUDIO_TEST_TOKEN", "synthetic-token")
    clip = wav_bytes(frames=3 * 24000)
    (tmp_path / "ref.wav").write_bytes(clip)
    speaker_file = tmp_path / "speakers.toml"
    speaker_file.write_text(
        'target_language = "zh"\nauthorization_ref = "synthetic-approval"\n'
        '[speakers.One]\nprovider = "local_hq"\n'
        '[speakers.One.reference]\naudio_path = "ref.wav"\n'
        f'sha256 = "{digest_bytes(clip)}"\nmode = "icl"\ntext = " Exact original. "\n'
    )

    async def run():
        served_revision = "unexpected"
        count = 0

        async def handle(request):
            nonlocal count
            count += 1
            assert await request.json() == {
                "model": "mock-model", "input": " 原样文本。 ", "language": "Chinese",
                "task_type": "Base", "ref_text": " Exact original. ",
                "ref_audio": "data:audio/wav;base64," + base64.b64encode(clip).decode(),
                "response_format": "wav", "x_vector_only_mode": False,
            }
            return web.Response(body=wav_bytes(), content_type="audio/wav",
                                headers={"X-Model-Revision": served_revision})

        async with speech_server(handle) as url:
            provider = provider_config(tmp_path / "providers.toml", url, "qwen3-tts-base")
            bindings = load_speaker_bindings(speaker_file)
            turn = SimpleNamespace(speaker="One", text=" 原样文本。 ")
            request, = speaker_requests([turn], bindings, {"local_hq": provider}, 1,
                                        tmp_path, tmp_path, require_ffmpeg())
            cache = tmp_path / "cache"
            with pytest.raises(SpeechError, match="unexpected model revision"):
                await synthesize_requests({request.key: request}, tmp_path, cache)
            assert count == 1 and list(cache.iterdir()) == []
            served_revision = "mock-1"
            assert request.key in await synthesize_requests({request.key: request}, tmp_path, cache)
            assert count == 2
            assert request.identity["reference"]["authorization_ref"] == "synthetic-approval"

    asyncio.run(run())
