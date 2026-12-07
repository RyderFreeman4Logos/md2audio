import asyncio

import pytest

import md2audio_verification as verifier
from md2audio_speech import SpeechError, digest_file, verify_wav
from test_external_speech import wav_bytes


CONFIG = """schema_version = 1
free_account_confirmed = true
authorization_namespace = "synthetic-approval"
requests_per_minute = 2
requests_per_day = 4
audio_seconds_per_hour = 30
audio_seconds_per_day = 40
"""


def config_file(tmp_path, extra=""):
    path = tmp_path / "verification.toml"
    path.write_text(CONFIG + extra)
    return path


@pytest.mark.parametrize(("expected", "heard", "language", "match"), [
    ("你好，世界。", "你好 世界", "zh", True),
    (" Wave, please! ", "wave please.", "en", True),
    ("OpenAI v2.5", "OpenAI v25", "en", False),
    ("The dose is -5 mg.", "The dose is 5 mg.", "en", False),
    ("8 mg", "8 g", "en", False),
    ("take .5 mg", "take 5 mg", "en", False),
    ("5!", "5", "en", False),
    ("8 Mg", "8 mg", "en", False),
    ('8 "', "8", "en", False),
    ("８ mg。", "8 mg.", "en", True),
    ("Can you stay?", "Can you stay.", "en", False),
    ("do not open", "do open", "en", False),
    ("read the note", "read the the note", "en", False),
    ("碼頭", "码头", "zh", False),
    ("原件", "元件", "zh", False),
    ("说 API", "说 app", "zh", False),
    ("!?", "", "zh", False),
])
def test_conservative_lexical_evidence(expected, heard, language, match):
    result = verifier.compare_text(expected, heard, language)
    assert result["match"] is match
    if expected != heard:
        assert result["raw_spans"]
    if language == "en":
        assert result["wer"]["distance"] == sum(result["wer"]["counts"].values())


def test_budget_rate_limit_resume_and_offline_replay(tmp_path, monkeypatch):
    config = verifier.load_verification_config(config_file(tmp_path, 'api_key_env = "SYNTHETIC_ASR_KEY"\n'))
    monkeypatch.setenv("SYNTHETIC_ASR_KEY", "synthetic")
    now = [1_000.0]
    monkeypatch.setattr(verifier.time, "time", lambda: now[0])
    path = tmp_path / "candidate.wav"
    path.write_bytes(wav_bytes(2400))
    wav = verify_wav(path, 24000)
    state = tmp_path / "state"
    calls = []

    def post(audio, language, token):
        assert audio == path.read_bytes() and language == "zh" and token == "synthetic"
        calls.append(audio)
        if len(calls) == 2:
            return 429, {"retry-after": "10", "x-ratelimit-reset-requests": "20s"}, None
        return 200, {}, {"text": "原样", "duration": .1, "segments": [{"start": 0, "end": .1}]}

    def restart():
        return verifier.GroqVerifier(config, state, transcribe=post)

    def check(segment, *, offline=False, use_cache=True):
        return restart().check("job", {"id": segment}, wav, digest_file(path), "zh",
                               use_cache=use_cache, offline=offline)

    assert not check("a")["cached"]
    with pytest.raises(verifier.VerificationDeferred, match="groq_rate_limited") as deferred:
        check("b")
    assert deferred.value.resume_at == 1020
    with pytest.raises(verifier.VerificationDeferred, match="cooldown"):
        check("b")
    monkeypatch.delenv("SYNTHETIC_ASR_KEY")
    assert check("a", offline=True)["cached"]
    with pytest.raises(verifier.VerificationDeferred, match="offline_asr_cache_miss"):
        check("b", offline=True)
    now[0] = 1021
    with pytest.raises(verifier.VerificationDeferred, match="local_requests_per_minute") as deferred:
        check("b")
    assert deferred.value.resume_at == 1060
    monkeypatch.setenv("SYNTHETIC_ASR_KEY", "synthetic")
    now[0] = 1061
    assert not check("b", use_cache=False)["cached"]
    with pytest.raises(verifier.VerificationDeferred, match="offline_asr_cache_miss"):
        check("b", offline=True)
    with pytest.raises(verifier.VerificationDeferred, match="local_audio_seconds_per_hour"):
        check("b")
    now[0] = 4662
    assert not check("b")["cached"]
    with pytest.raises(verifier.VerificationDeferred, match="local_requests_per_day"):
        check("c")
    assert len(calls) == 4
    usage = restart().usage("job")
    assert usage["requests"] == 4
    assert usage["estimated_billed_audio_seconds"] == 40
    assert usage["audio_seconds"] == .4 and usage["reported_audio_seconds"] == pytest.approx(.3)
    assert usage["rate_limited"] == 1 and usage["actual_charges"] is None


def test_invalid_config_and_unknown_upload_fail_closed(tmp_path, monkeypatch):
    path = config_file(tmp_path)
    path.write_text(CONFIG.replace("true", "false"))
    with pytest.raises(SpeechError, match="free_account_confirmed"):
        verifier.load_verification_config(path)
    path.write_text(CONFIG + "max_upload_bytes = 25000001\n")
    with pytest.raises(SpeechError, match="upload ceiling"):
        verifier.load_verification_config(path)
    path.write_text(CONFIG + 'api_key_env = "SYNTHETIC_ASR_KEY"\n')
    cfg = verifier.load_verification_config(path)
    monkeypatch.setenv(cfg.api_key_env, "synthetic")
    path = tmp_path / "candidate.wav"
    path.write_bytes(wav_bytes(240))
    calls = []

    def post(*args):
        calls.append(1)
        raise TimeoutError("secret response")

    for reason in ("transport_outcome_unknown", "cooldown_or_unknown_upload"):
        instance = verifier.GroqVerifier(cfg, tmp_path / "state", transcribe=post)
        with pytest.raises(verifier.VerificationDeferred, match=reason):
            instance.check("job", {"id": "a"}, verify_wav(path, 24000), digest_file(path), "zh",
                           use_cache=True, offline=False)
    assert calls == [1]
    assert instance.usage("job")["unknown_outcomes"] == 1


def test_groq_http_boundary(monkeypatch):
    candidate = wav_bytes()

    class Response:
        status = 200
        headers = {"x-ratelimit-remaining-requests": "7", "Set-Cookie": "skip-me"}

        @property
        def content(self):
            return self

        async def iter_chunked(self, size):
            yield b'{"text":"mock"}'

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    class Session(Response):
        def __init__(self, **options):
            assert options["trust_env"] is False

        def post(self, url, *, headers, data, allow_redirects):
            assert url == verifier.ENDPOINT and url.endswith("/audio/transcriptions")
            assert headers["Authorization"] == "Bearer synthetic"
            assert allow_redirects is False
            fields = {params["name"]: value for params, _, value in data._fields}
            assert fields == {**verifier.OPTIONS, "language": "zh", "file": candidate}
            return Response()

    monkeypatch.setattr(verifier.aiohttp, "ClientSession", Session)
    assert asyncio.run(verifier._post(candidate, "zh", "synthetic")) == (
        200, {"x-ratelimit-remaining-requests": "7"}, {"text": "mock"},
    )


def test_malformed_response_still_honors_request_quota_reset(tmp_path, monkeypatch):
    cfg = verifier.load_verification_config(config_file(tmp_path, 'api_key_env = "SYNTHETIC_ASR_KEY"\n'))
    monkeypatch.setenv(cfg.api_key_env, "synthetic")
    now = [10_000.]
    monkeypatch.setattr(verifier.time, "time", lambda: now[0])
    path = tmp_path / "candidate.wav"
    path.write_bytes(wav_bytes(240))
    calls = []

    def post(*args):
        calls.append(1)
        return 200, {"x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "4m2s"}, None

    def check():
        instance = verifier.GroqVerifier(cfg, tmp_path / "state", transcribe=post)
        return instance.check("job", {"id": "a"}, verify_wav(path, 24000), digest_file(path), "zh",
                              use_cache=True, offline=False)

    with pytest.raises(SpeechError, match="invalid transcription"):
        check()
    with pytest.raises(verifier.VerificationDeferred, match="cooldown") as deferred:
        check()
    assert deferred.value.resume_at == 10_242
    assert calls == [1]
