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


def wav_bytes(frames=240, sample=1000, rate=24000, *, alternate=False):
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", ""))
        positive = sample.to_bytes(2, "little", signed=True)
        if alternate:
            negative = (-sample).to_bytes(2, "little", signed=True)
            pcm = (positive + negative) * (frames // 2) + positive * (frames % 2)
        else:
            pcm = positive * frames
        stream.writeframes(pcm)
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
    clip = wav_bytes(frames=3 * 24000, alternate=True)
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


def test_mixed_cli_edge_serial_and_external_lane_independent(tmp_path, monkeypatch, capsys):
    import subprocess
    import sys
    import threading

    import md2audio

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("MD2AUDIO_TEST_TOKEN", "synthetic-token")
    edge_wave = tmp_path / "edge.wav"
    edge_wave.write_bytes(wav_bytes(2400))
    edge_mp3 = tmp_path / "edge.mp3"
    subprocess.run([require_ffmpeg(), "-loglevel", "error", "-i", str(edge_wave), str(edge_mp3)], check=True)
    document = tmp_path / "dialogue.md"
    document.write_text("**Edge:** First\n**HQ:** Second\n**Edge:** Third\n**HQ:** Fourth\n")
    speakers = tmp_path / "speakers.toml"
    speakers.write_text(
        '[speakers.Edge]\nvoice = "zh-CN-YunyangNeural"\n'
        '[speakers.HQ]\nprovider = "local_hq"\nvoice = "preset-test"\n'
    )
    config, output = tmp_path / "providers.toml", tmp_path / "out.mp3"
    edge_entered = threading.Event()
    external_received = threading.Event()
    edge_order = []
    external_order = []
    def fetch_voices():
        assert external_received.is_set() or sys.argv[1] == "synth"
        return [{"ShortName": "zh-CN-YunyangNeural", "Locale": "zh-CN", "Gender": "Male"}]

    monkeypatch.setattr(md2audio, "fetch_voices", fetch_voices)

    def edge_render(turns, voices, speed, output, *, use_cache):
        turn, = turns
        assert voices == {"Edge": "zh-CN-YunyangNeural"}
        edge_order.append(turn.text)
        if turn.text == "First":
            edge_entered.set()
            assert external_received.wait(4)
            assert edge_order == ["First"]
        output.write_bytes(edge_mp3.read_bytes())
        return [{"text": turn.text, "offset": 0, "duration": 1_000_000}]

    monkeypatch.setattr(md2audio, "synthesize_dialogue", edge_render)

    async def handle(request):
        body = await request.json()
        assert body["voice"] == "preset-test"
        external_order.append(body["input"])
        if len(external_order) == 2:
            assert await asyncio.to_thread(edge_entered.wait, 4)
            external_received.set()
        return web.Response(body=wav_bytes(2400), content_type="audio/wav")

    async def run():
        async with speech_server(handle) as url:
            provider_config(config, url)
            config_args = ["--speaker-config", str(speakers), "--provider-config", str(config)]
            monkeypatch.setattr(sys, "argv", ["md2audio", "voices", "--json", *config_args])
            md2audio.main()
            catalog = json.loads(capsys.readouterr().out)
            assert catalog["speakers"]["HQ"]["voice"] == "preset-test"

            dialogue_args = [str(document), "--multi-speaker", *config_args]
            monkeypatch.setattr(sys, "argv", ["md2audio", "plan", "--json", *dialogue_args])
            md2audio.main()
            preview = json.loads(capsys.readouterr().out)
            assert [turn["provider"] for turn in preview["turns"]] == ["edge", "local_hq"] * 2
            assert preview["turns"][1]["cache"] == "pending"
            assert external_order == edge_order == []

            monkeypatch.setattr(sys, "argv", ["md2audio", "synth", *dialogue_args, "-o", str(output), "--srt"])
            await asyncio.to_thread(md2audio.main)

    asyncio.run(run())
    assert edge_order == ["First", "Third"]
    assert sorted(external_order) == ["Fourth", "Second"]
    subtitles = output.with_suffix(".srt").read_text()
    assert subtitles.index("First") < subtitles.index("Second") < subtitles.index("Third") < subtitles.index("Fourth")


def test_cancel_keeps_successes_and_removes_pending_files(tmp_path, monkeypatch):
    monkeypatch.setenv("MD2AUDIO_TEST_TOKEN", "synthetic-token")

    async def run():
        blocked = asyncio.Event()
        release = asyncio.Event()

        async def handle(request):
            if (await request.json())["input"] == "Blocked":
                blocked.set()
                await release.wait()
            return web.Response(body=wav_bytes(), content_type="audio/wav")

        async with speech_server(handle) as url:
            provider = provider_config(tmp_path / "providers.toml", url)
            first = preset_request(provider, "First", "test-voice", 1)
            second = preset_request(provider, "Blocked", "test-voice", 1)
            cache = tmp_path / "cache"
            task = asyncio.create_task(synthesize_requests({first.key: first, second.key: second}, tmp_path, cache))
            try:
                await asyncio.wait_for(blocked.wait(), 4)
                async def wait_for_receipt():
                    while not (cache / f"{first.key}.json").is_file():
                        await asyncio.sleep(0.01)

                await asyncio.wait_for(wait_for_receipt(), 4)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert not (cache / f"{second.key}.json").exists()
                assert not list(cache.glob(".speech-*"))
                monkeypatch.delenv("MD2AUDIO_TEST_TOKEN")
                assert first.key in await synthesize_requests({first.key: first}, tmp_path, cache)
            finally:
                release.set()

    asyncio.run(run())


def test_oversized_response_and_unknown_outcome_never_retry(tmp_path, monkeypatch):
    from md2audio_speech import MAX_WAV_BYTES

    monkeypatch.setenv("MD2AUDIO_TEST_TOKEN", "synthetic-token")

    async def run():
        calls = []
        release = asyncio.Event()

        async def handle(request):
            text = (await request.json())["input"]
            calls.append(text)
            if text == "Oversized":
                response = web.StreamResponse(headers={"Content-Type": "audio/wav",
                                                       "Content-Length": str(MAX_WAV_BYTES + 1)})
                await response.prepare(request)
                return response
            await release.wait()
            return web.Response(body=wav_bytes(), content_type="audio/wav")

        async with speech_server(handle) as url:
            provider = provider_config(tmp_path / "providers.toml", url, timeout=0.25)
            try:
                cache = tmp_path / "cache"
                for text, error in (("Oversized", "bounded audio/wav"), ("Timeout", "transport outcome unknown")):
                    turn = preset_request(provider, text, "test-voice", 1)
                    with pytest.raises(SpeechError, match=error):
                        await synthesize_requests({turn.key: turn}, tmp_path, cache)
                assert calls == ["Oversized", "Timeout"]
                assert list(cache.iterdir()) == []
            finally:
                release.set()

    asyncio.run(run())


def test_slow_cache_publication_does_not_block_other_responses(tmp_path, monkeypatch):
    import threading

    import md2audio_speech

    monkeypatch.setenv("MD2AUDIO_TEST_TOKEN", "synthetic-token")
    publishing_first = threading.Event()
    published_second = threading.Event()
    original_store = md2audio_speech.store_audio

    def store(request, audio, cache, checksum):
        if request.fields["input"] == "First":
            publishing_first.set()
            assert published_second.wait(3), "second response could not finish during first publication"
        result = original_store(request, audio, cache, checksum)
        if request.fields["input"] == "Second":
            published_second.set()
        return result

    monkeypatch.setattr(md2audio_speech, "store_audio", store)

    async def run():
        async def handle(request):
            if (await request.json())["input"] == "Second":
                assert await asyncio.to_thread(publishing_first.wait, 4)
            return web.Response(body=wav_bytes(), content_type="audio/wav")

        async with speech_server(handle) as url:
            provider = provider_config(tmp_path / "providers.toml", url, timeout=2)
            turns = [preset_request(provider, text, "test-voice", 1) for text in ("First", "Second")]
            requests = {turn.key: turn for turn in turns}
            cache = tmp_path / "cache"
            assert set(await synthesize_requests(requests, tmp_path, cache)) == set(requests)
            assert len(list(cache.glob("*.json"))) == 2

    asyncio.run(run())


def test_cancel_waits_for_active_cache_publication(tmp_path, monkeypatch):
    import threading

    import md2audio_speech

    monkeypatch.setenv("MD2AUDIO_TEST_TOKEN", "synthetic-token")
    publishing = threading.Event()
    release = threading.Event()
    original_store = md2audio_speech.store_audio

    def store(request, audio, cache, checksum):
        publishing.set()
        assert release.wait(8)
        return original_store(request, audio, cache, checksum)

    monkeypatch.setattr(md2audio_speech, "store_audio", store)

    async def run():
        async def handle(request):
            return web.Response(body=wav_bytes(), content_type="audio/wav")

        async with speech_server(handle) as url:
            provider = provider_config(tmp_path / "providers.toml", url)
            turn = preset_request(provider, "Complete response", "test-voice", 1)
            requests = {turn.key: turn}
            cache = tmp_path / "cache"
            task = asyncio.create_task(synthesize_requests(requests, tmp_path, cache))
            try:
                assert await asyncio.to_thread(publishing.wait, 5)
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
                assert len(list(cache.glob(".speech-*"))) == 1
                assert not list(cache.glob("*.json"))
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not list(cache.glob(".speech-*"))
            monkeypatch.delenv("MD2AUDIO_TEST_TOKEN")
            assert turn.key in await synthesize_requests(requests, tmp_path, cache)

    asyncio.run(run())
