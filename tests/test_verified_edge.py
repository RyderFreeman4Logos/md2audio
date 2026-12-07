import asyncio
import io
import json
import struct
import subprocess
import wave

import pytest

import md2audio
import md2audio_edge as edge
import md2audio_verification as verifier
from md2audio_dialogue import DialogueTurn
from md2audio_speech import SpeechError, digest_bytes, digest_file, require_ffmpeg
from test_verification import config_file
from test_verified_plan import invoke


@pytest.fixture
def edge_mp3():
    def encode(value):
        return subprocess.check_output([
            require_ffmpeg(), "-nostdin", "-loglevel", "error", "-f", "s16le", "-ar", "24000",
            "-ac", "1", "-i", "-", "-c:a", "libmp3lame", "-b:a", "48k", "-write_xing", "0",
            "-id3v2_version", "0", "-f", "mp3", "-",
        ], input=struct.pack("<h", value) * 4800)

    return [encode(number * 2000) for number in range(1, 5)]


def boundaries(text, offset=0, duration=2_000_000, kind="SentenceBoundary"):
    return [{"type": kind, "offset": offset, "duration": duration, "text": text}]


@pytest.mark.parametrize(("offset", "status"), [
    (29_875_000, "complete"),
    (29_874_999, "invalid_timing"),
    (1_000_000, "invalid_timing"),
])
def test_edge_sentence_boundaries_allow_the_observed_50ms_overlap(offset, status):
    first = "這是一段合成語音測試。"
    second = "今天有兩個簡短的句子。"
    voice = "zh-TW-HsiaoChenNeural"
    plan = edge.prepare_edge([DialogueTurn("A", first + second)], {"A": voice}, 1.0, "0" * 64)
    events = boundaries(first, offset=1_000_000, duration=29_375_000)
    events += boundaries(second, offset=offset, duration=28_625_000)
    evidence = edge.boundary_evidence(plan.requests[0], events, 141_696, digest_bytes(b"fixture"))
    assert evidence["status"] == status


def setup_edge(tmp_path, monkeypatch, raw, selectors, fake):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("SYNTHETIC_ASR_KEY", "literal-fake")
    source = tmp_path / "script.md"
    source.write_bytes(raw)
    config = config_file(tmp_path, 'api_key_env = "SYNTHETIC_ASR_KEY"\n')
    config.write_text(config.read_text().replace("= 2\n", "= 10\n").replace("= 4\n", "= 10\n")
                      .replace("= 30\n", "= 100\n").replace("= 40\n", "= 100\n"))
    report = tmp_path / "report.json"
    output = tmp_path / "speech.mp3"
    calls = []

    class Communicate:
        def __init__(self, text, voice, *, rate, boundary):
            assert rate == "+0%" and boundary == "SentenceBoundary"
            calls.append((text, voice))
            self.audio, self.events = fake(text, voice, len(calls))

        async def stream(self):
            yield {"type": "audio", "data": self.audio[:17]}
            for event in self.events:
                yield event
            yield {"type": "audio", "data": self.audio[17:]}

    def forbidden(*args):
        raise AssertionError("An unrelated provider or voice-list request was attempted")

    monkeypatch.setattr(edge.edge_tts, "Communicate", Communicate)
    monkeypatch.setattr(md2audio, "fetch_voices", forbidden)
    monkeypatch.setattr(verifier, "_transcribe", forbidden)
    args = (*selectors, source, "-o", output, "--verification-config", config, "--verification-report", report)
    return args, ["synth", *args, "--verify", "--free-tier-only"], report, output, calls


def test_edge_dialogue_selective_retry_429_validation_and_order(tmp_path, monkeypatch, edge_mp3, capsys):
    speaker_file = tmp_path / "speakers.toml"
    a_voice = "zh-CN-YunyangNeural"
    b_voice = "zh-TW-HsiaoChenNeural"
    speaker_file.write_text(f'[speakers.A]\nvoice = "{a_voice}"\n[speakers.B]\nvoice = "{b_voice}"\n')
    first, second, third = "不可以使用3毫克。", "API 不應使用二點五毫克。", "最後保留 B2。"
    raw = f"**A:** {first}\r\n\r\n**B:** {second}\r\n\r\n**A:** {third}\r\n".encode()
    clock = [1000.]
    asr_calls = []
    monkeypatch.setattr(verifier.time, "time", lambda: clock[0])

    def fake(text, voice, call):
        return edge_mp3[call - 1], boundaries(text)

    args, synth, path, output, calls = setup_edge(
        tmp_path, monkeypatch, raw, ("--no-strip", "--multi-speaker", "--speaker-config", speaker_file), fake,
    )

    def post(audio, language, token):
        assert language == "zh" and token == "literal-fake"
        with wave.open(io.BytesIO(audio)) as stream:
            assert stream.getframerate() == 24_000
            stream.setpos(2200)
            number = round(struct.unpack("<h", stream.readframes(1))[0] / 2000)
        asr_calls.append(number)
        if number == 3 and asr_calls.count(3) == 1:
            return 429, {"retry-after": "2"}, None
        heard = {1: "不可以使用三毫克", 2: "API 應使用二點五毫克", 3: "API 不应使用2.5毫克", 4: third}[number]
        return 200, {}, {"text": heard, "duration": .216}

    monkeypatch.setattr(verifier, "_transcribe", post)

    async def run():
        assert await invoke(monkeypatch, *synth, "--verify-offline") == 4
        assert json.loads(path.read_bytes())["reason"] == "offline_edge_candidate_cache_miss"
        assert calls == asr_calls == []
        assert await invoke(monkeypatch, *synth) == 4
        deferred = json.loads(path.read_bytes())
        assert deferred["resume_after_unix"] == 1002
        assert [item["status"] for item in deferred["segments"]] == [
            "verified_asr_consistent", "deferred", "pending",
        ]
        assert calls == [(first, a_voice), (second, b_voice), (second, b_voice)]
        assert asr_calls == [1, 2, 3]
        clock[0] += 61
        assert await invoke(monkeypatch, *synth) == 0
        assert calls == [(first, a_voice), (second, b_voice), (second, b_voice), (third, a_voice)]
        assert asr_calls == [1, 2, 3, 3, 4]
        report = json.loads(path.read_bytes())
        assert "literal-fake" not in path.read_text()
        assert path.stat().st_mode & 0o777 == 0o600
        assert report["synthesis_mode"] == "edge-preset" and report["input_file_sha256"] == digest_bytes(raw)
        assert report["voice_map"] == {"A": a_voice, "B": b_voice}
        assert report["tts"]["client_version"] == edge.edge_tts.__version__
        assert report["budget"]["estimated_billed_audio_seconds"] == 50
        assert report["output"]["sha256"] == digest_file(output)
        assert [item["id"] for item in report["segments"]] == [f"turn-{i:06d}-split-000001" for i in (1, 2, 3)]
        for item, text, speaker in zip(report["segments"], (first, second, third), ("A", "B", "A")):
            assert item["source"]["speaker"] == speaker
            assert item["expected_text"] == item["source"]["original_text"] == text
            selected = item["candidates"][item["selected_attempt"]]
            evidence = selected["edge_boundary"]
            assert evidence["status"] == "complete" and evidence["events"] == boundaries(text)
            assert evidence["requested_type"] == "SentenceBoundary"
            assert evidence["observed_types"] == ["SentenceBoundary"]
        assert report["segments"][1]["selected_attempt"] == 1
        assert report["segments"][0]["candidates"][0]["comparison"]["match_kind"] == "mandarin_equivalence"
        assert report["segments"][1]["candidates"][0]["comparison"]["critical_differences"] == [
            "negation_or_modality",
        ]

        monkeypatch.delenv("SYNTHETIC_ASR_KEY")
        assert await invoke(monkeypatch, "verify-report", *args) == 0
        validated = json.loads(capsys.readouterr().out.splitlines()[-1])
        assert set(validated) == {"schema", "status", "synthesis_mode", "input_file_sha256", "voice_map",
                                  "plan_sha256", "text_sha256", "candidate_sha256", "output"}
        # Rebuild from the same cached candidate and ASR bytes without an established report.
        receipt = path.read_bytes()
        path.unlink()
        assert await invoke(monkeypatch, *synth, "--verify-offline") == 0
        assert len(calls) == 4 and len(asr_calls) == 5
        assert json.loads(path.read_bytes())["output"] == report["output"]
        speaker_file.write_text(f'[speakers.A]\nvoice = "{b_voice}"\n[speakers.B]\nvoice = "{a_voice}"\n')
        assert await invoke(monkeypatch, "verify-report", *args) == 1
        assert await invoke(monkeypatch, *synth, "--verify-offline") == 1
        speaker_file.write_text(f'[speakers.A]\nvoice = "{a_voice}"\n[speakers.B]\nvoice = "{b_voice}"\n')
        args[4].write_bytes(raw.replace(b"\r\n", b"\n"))
        assert await invoke(monkeypatch, "verify-report", *args) == 1
        args[4].write_bytes(raw)
        for corrupt in ("boundary", "order"):
            changed = json.loads(receipt)
            if corrupt == "boundary":
                changed["segments"][0]["candidates"][0]["edge_boundary"]["events"][0]["offset"] = 5_000_000
            else:
                changed["segments"].reverse()
            path.write_text(json.dumps(changed))
            assert await invoke(monkeypatch, "verify-report", *args) == 1
        path.write_bytes(receipt)
        assert await invoke(monkeypatch, "verify-report", *args) == 0

    asyncio.run(run())
    pcm = subprocess.check_output([require_ffmpeg(), "-loglevel", "error", "-i", str(output), "-f", "s16le", "-"])
    frames = json.loads(path.read_bytes())["output"]["frames"] // 3
    assert len(pcm) == 6 * frames
    assert [round(struct.unpack_from("<h", pcm, 2 * (i * frames + frames // 2))[0] / 2000)
            for i in range(3)] == [1, 3, 4]


@pytest.mark.parametrize("problem", ["missing", "repeated", "wrong", "invalid_timing", "partial", "unexpected_type"])
def test_bad_edge_boundary_or_audio_does_not_upload(tmp_path, monkeypatch, edge_mp3, problem):
    text = "保留這一句。"

    def fake(value, voice, call):
        events = {
            "missing": [],
            "repeated": boundaries(value, duration=1_000_000) + boundaries(value, offset=1_000_000,
                                                                         duration=1_000_000),
            "wrong": boundaries("換了一句。"),
            "invalid_timing": boundaries(value, offset=9_000_000),
            "partial": boundaries(value),
            "unexpected_type": boundaries(value, kind="WordBoundary"),
        }[problem]
        return edge_mp3[0][:-9] if problem == "partial" else edge_mp3[0], events

    _, synth, path, output, calls = setup_edge(tmp_path, monkeypatch, text.encode(), ("--no-strip",), fake)
    assert asyncio.run(invoke(monkeypatch, *synth, "--max-verification-retries", 0)) == 3
    report = json.loads(path.read_bytes())
    candidate = report["segments"][0]["candidates"][0]
    assert report["reason"] == candidate["status"] == "edge_candidate_rejected"
    assert candidate["edge_boundary"]["status"] == {
        "repeated": "coverage_mismatch", "wrong": "coverage_mismatch", "partial": "invalid_audio",
    }.get(problem, problem)
    assert not output.exists() and report["budget"]["requests"] == 0 and calls == [(text, md2audio.DEFAULT_VOICE)]


def test_rejected_boundary_retries_before_lexical_check(tmp_path, monkeypatch, edge_mp3):
    raw = b"**Preserve** Markdown processing.\n"
    text = "Preserve Markdown processing."

    def fake(value, voice, call):
        assert value == text
        return edge_mp3[0], [] if call == 1 else boundaries(value)

    voice = "en-US-EmmaMultilingualNeural"
    args, synth, path, output, calls = setup_edge(tmp_path, monkeypatch, raw, ("--voice", voice), fake)
    monkeypatch.setattr(verifier, "_transcribe", lambda *args: (200, {}, {"text": text}))

    async def run():
        assert await invoke(monkeypatch, *synth) == 0
        assert await invoke(monkeypatch, "verify-report", *args) == 0

    asyncio.run(run())
    item, = json.loads(path.read_bytes())["segments"]
    assert item["selected_attempt"] == 1 and item["expected_text"] == text
    assert item["candidates"][0]["status"] == "edge_candidate_rejected"
    assert calls == [(text, voice)] * 2 and output.exists()


@pytest.mark.parametrize("http_status, verdict", [(401, 1), (429, 4), (503, 4)])
def test_edge_http_refusal_and_deferral(tmp_path, monkeypatch, http_status, verdict):
    class UpstreamError(Exception):
        status = http_status

    def fail(*args):
        raise UpstreamError()

    _, synth, path, output, calls = setup_edge(tmp_path, monkeypatch, "保留".encode(), (), fail)
    output.write_bytes(b"existing unverified output")
    assert asyncio.run(invoke(monkeypatch, *synth)) == 1
    assert output.read_bytes() == b"existing unverified output" and not path.exists() and not calls
    output.unlink()
    assert asyncio.run(invoke(monkeypatch, *synth)) == verdict
    assert json.loads(path.read_bytes())["status"] == ("failed" if verdict == 1 else "deferred")
    assert not output.exists() and len(calls) == 1


def test_legacy_cache_stays_usable_without_seeding_unbound_evidence(tmp_path, monkeypatch, edge_mp3):
    text, voice = "保留這一句。", "zh-TW-HsiaoChenNeural"
    turn = DialogueTurn("A", text)
    speakers = tmp_path / "speakers.toml"
    speakers.write_text(f'[speakers.A]\nvoice = "{voice}"\n')
    selectors = ("--no-strip", "--multi-speaker", "--speaker-config", speakers)
    _, synth, path, output, calls = setup_edge(tmp_path, monkeypatch, f"**A:** {text}".encode(), selectors, None)
    directory = md2audio._dialogue_cache_dir()
    identity = md2audio._dialogue_turn_identity(turn, voice, 1)
    legacy = [{"offset": 0, "duration": 2_000_000, "text": text}]
    md2audio._write_cached_dialogue_turn(directory, identity, edge_mp3[0], legacy)
    assert asyncio.run(invoke(monkeypatch, *synth, "--verify-offline")) == 4
    assert json.loads(path.read_bytes())["reason"] == "offline_edge_candidate_cache_miss"
    assert not output.exists() and not calls
    assert md2audio.synthesize_dialogue([turn], {"A": voice}, 1, output) == legacy
    assert output.read_bytes() == edge_mp3[0] and not calls


def test_legacy_boundary_signature_still_requires_asr(tmp_path, monkeypatch, edge_mp3):
    text = "保留這一句。"
    args, synth, path, output, _ = setup_edge(tmp_path, monkeypatch, text.encode(), (), None)

    class LegacyCommunicate:
        def __init__(self, text, voice, *, rate):
            pass

        async def stream(self):
            yield {"type": "audio", "data": edge_mp3[0]}

    asr = []
    monkeypatch.setattr(edge.edge_tts, "Communicate", LegacyCommunicate)

    def post(*args):
        asr.append(True)
        return 200, {}, {"text": text}

    monkeypatch.setattr(verifier, "_transcribe", post)
    assert asyncio.run(invoke(monkeypatch, *synth)) == 0
    boundary = json.loads(path.read_bytes())["segments"][0]["candidates"][0]["edge_boundary"]
    assert boundary["status"] == "unsupported" and boundary["requested_type"] is None
    assert asr == [True] and output.exists()
    assert asyncio.run(invoke(monkeypatch, "verify-report", *args)) == 0


def test_yunjhe_conversion_provenance_and_unavailable_stream(tmp_path, monkeypatch):
    original = "请读 API，不要改数字。"
    effective = "請讀 API，不要改數字。"
    voice = "zh-TW-YunJheNeural"

    def opencc(executable, *args, text=""):
        assert executable == "/synthetic/opencc"
        if args == ("--version",):
            return "OpenCC synthetic version"
        if args == ("-c", "s2t.json"):
            assert text == original
            return effective
        assert args == ("-c", "t2s.json") and text in (original, effective)
        return original

    def unavailable(text, sent_voice, attempt):
        assert sent_voice == voice and text == effective
        raise edge.edge_tts.exceptions.NoAudioReceived("synthetic")

    original_which = edge.shutil.which
    monkeypatch.setattr(edge.shutil, "which",
                        lambda name: "/synthetic/opencc" if name == "opencc" else original_which(name))
    monkeypatch.setattr(edge, "_opencc", opencc)
    _, synth, path, output, calls = setup_edge(
        tmp_path, monkeypatch, original.encode(), ("--no-strip", "--voice", voice), unavailable,
    )
    assert asyncio.run(invoke(monkeypatch, *synth, "--max-verification-retries", 0)) == 3
    segment = json.loads(path.read_bytes())["segments"][0]
    assert segment["candidates"][0]["edge_boundary"]["status"] == "no_audio"
    assert segment["source"]["original_text"] == original and segment["expected_text"] == effective
    assert segment["source"]["conversion"] == {"config": "s2t.json", "opencc_version": "OpenCC synthetic version"}
    assert calls == [(effective, voice)] and not output.exists()

    for other in ("zh-TW-HsiaoChenNeural", "zh-CN-YunyangNeural"):
        request, = edge.prepare_edge([DialogueTurn("A", original)], {"A": other}, 1, "file").requests
        assert request.fields["input"] == original and request.context["source"]["conversion"] is None


def test_edge_splits_stable_and_lossless_for_nonseparator_text():
    text = ("第一部分使用 API v2.5，保留數字。 " * 35).strip()
    turns = [DialogueTurn("A", text), DialogueTurn("B", "不應省略第二人。")]
    voices = {"A": "zh-CN-YunyangNeural", "B": "zh-TW-HsiaoChenNeural"}
    requests = edge.prepare_edge(turns, voices, 1.2, "file").requests
    assert requests == edge.prepare_edge(turns, voices, 1.2, "file").requests
    current = 0
    for split, request in enumerate(requests[:-1], 1):
        source = request.context["source"]
        assert request.context["id"] == f"turn-000001-split-{split:06d}"
        start, end = source["start_char"], source["end_char"]
        assert all(char.isspace() for char in text[current:start])
        assert request.fields["input"] == text[start:end] and request.fields["rate"] == "+19%"
        current = end
    assert current == len(text) and len(requests) > 2
    assert requests[-1].context["id"] == "turn-000002-split-000001"
    with pytest.raises(SpeechError, match="word or phrase break"):
        list(edge._splits("LONG" * 400))


@pytest.mark.parametrize(("expected", "heard", "matches"), [
    ("用3毫克的藥", "用三毫克的药", True),
    ("劑量為2.50毫克", "剂量為二點五零毫克", True),
    ("共99毫升", "共九十九毫升", True),
    ("API 讀碼頭", "API 读码头", True),
    ("API 讀碼頭", "APP 读码头", False),
    ("不可用3毫克", "可用三毫克", False),
    ("使用3毫克", "使用三公克", False),
    ("使用3.0毫克", "使用三毫克", False),
    ("使用0.5毫克", "使用五毫克", False),
    ("使用-3毫克", "使用三毫克", False),
    ("使用-3毫克", "使用-三毫克", False),
    ("使用100毫克", "使用一百毫克", False),
    ("編號03毫克", "編號三毫克", False),
    ("髮型", "发型", False),
    ("發型", "髮型", False),
    ("原件", "元件", False),
])
def test_edge_lexical_policy_is_narrow_and_locale_bound(expected, heard, matches):
    comparison = verifier.compare_text(expected, heard, "zh", locale="zh-TW")
    assert comparison["match"] is matches
    assert comparison["raw_spans"]
    assert not verifier.compare_text(expected, heard, "ja", locale="ja-JP")["match"]
