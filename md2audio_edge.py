"""Pinned Edge preset requests and candidate evidence for strict verification."""

from __future__ import annotations

import asyncio
import fcntl
import inspect
import math
import os
import re
import shutil
import stat
import subprocess
import unicodedata
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from xml.sax.saxutils import escape

import edge_tts

from md2audio_dialogue import DialogueTurn
from md2audio_speech import (
    SHA256, Audio, Provider, SpeechError, SpeechRequest, convert_audio, digest_bytes, verify_wav,
)
from md2audio_verification import VerificationDeferred


MODE = "edge-preset"
RATE = 24_000
BOUNDARY = "SentenceBoundary"
BOUNDARY_TYPES = ("SentenceBoundary", "WordBoundary")
MAX_TEXT_BYTES = 1024  # Below the SDK's escaped SSML split limit.
MAX_AUDIO_BYTES = 1_000_000
MAX_BOUNDARIES = 4096
EMPTY_AUDIO_SHA256 = digest_bytes(b"")
VOICE = re.compile(r"(?P<locale>[a-z]{2}(?:-[A-Z][a-z]{3})?-(?:[A-Z]{2}|[0-9]{3})(?:-[a-z]+)*)"
                   r"-[A-Za-z][A-Za-z0-9]*Neural")
BREAKS = re.compile(r"\s+|(?<=[。！？；，、])|(?<=[.!?;])(?=\s)")
SENTENCE_ENDS = ".!?;。！？；"
NUMBER_CHARS = "〇零一二三四五六七八九十百千萬万億亿"


@dataclass(frozen=True)
class EdgePlan:
    requests: list[SpeechRequest]
    voice_map: dict[str, str]
    input_file_sha256: str

    @property
    def languages(self) -> set[str]:
        return {request.context["source"]["asr_language"] for request in self.requests}


def _opencc(executable: str, *args: str, text: str = "") -> str:
    try:
        result = subprocess.run([executable, *args], input=text, encoding="utf-8",
                                capture_output=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError, UnicodeError):
        raise SpeechError("OpenCC could not apply the required zh-TW script conversion") from None
    return result.stdout or result.stderr


def _taiwan_text(original: str, executable: str) -> str:
    converted = _opencc(executable, "-c", "s2t.json", text=original)
    simplified = _opencc(executable, "-c", "t2s.json", text=original)
    # Preserve exact spans and all non-Han characters. Use script conversion without regional vocabulary.
    if (len(original) != len(converted) or len(original) != len(simplified)
            or any(before != after and not (
                before == simple
                and unicodedata.name(before, "").startswith("CJK UNIFIED IDEOGRAPH")
                and unicodedata.name(after, "").startswith("CJK UNIFIED IDEOGRAPH")
            ) for before, after, simple in zip(original, converted, simplified))
            or simplified != _opencc(executable, "-c", "t2s.json", text=converted)):
        raise SpeechError("OpenCC script conversion did not preserve the original Edge text")
    return converted


def _splits(text: str):
    """Split only at word/phrase breaks and return character ranges into the turn."""
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]", text):
        raise SpeechError("Edge verification input contains unsupported speech characters")
    start = previous = natural = 0
    breaks = (match for match in BREAKS.finditer(text) if not _numeric_break(text, match))
    for end in chain((match.end() for match in breaks), (len(text),)):
        if len(escape(text[start:end]).encode("utf-8")) > MAX_TEXT_BYTES:
            stop = natural or previous
            if stop <= start:
                raise SpeechError("Edge verification needs a word or phrase break in a long text span")
            yield from _trim_span(text, start, stop)
            start = stop
            natural = 0
            if len(escape(text[start:end]).encode("utf-8")) > MAX_TEXT_BYTES:
                if previous <= start or len(escape(text[previous:end]).encode("utf-8")) > MAX_TEXT_BYTES:
                    raise SpeechError("Edge verification needs a word or phrase break in a long text span")
                yield from _trim_span(text, start, previous)
                start = previous
        if end and text[end - 1] in SENTENCE_ENDS + "\n":
            natural = end
        previous = end
    yield from _trim_span(text, start, len(text))


def _numeric_break(text: str, match: re.Match) -> bool:
    if not match.start() or match.end() == len(text):
        return False
    left = match.start() - 1
    if text[left] in "，、":
        left -= 1
    if left < 0:
        return False
    before, after = text[left], text[match.end()]
    return (before.isdecimal() or before in NUMBER_CHARS) and (after.isdecimal() or after in NUMBER_CHARS)


def _trim_span(text: str, start: int, end: int):
    part = text[start:end]
    trimmed = part.strip(" \t\r\n")
    if trimmed:
        start += len(part) - len(part.lstrip(" \t\r\n"))
        yield start, start + len(trimmed)


def prepare_edge(turns: list[DialogueTurn], voices: dict[str, str], speed: float, input_sha: str) -> EdgePlan:
    percent = (speed - 1) * 100
    if not math.isfinite(percent) or speed <= 0:
        raise SpeechError("Verified Edge speed must be positive with a finite percentage")
    rate = f"{int(percent):+d}%"
    boundary = BOUNDARY if "boundary" in inspect.signature(edge_tts.Communicate).parameters else None
    client_version = edge_tts.__version__
    provider = Provider("edge", "edge-tts", MODE, "unreported", None, MODE, RATE, 60, 10, MAX_TEXT_BYTES, None)
    executable = None
    conversion = None
    if "zh-TW-YunJheNeural" in voices.values():
        executable = shutil.which("opencc")
        if not executable:
            raise SpeechError("Verified zh-TW-YunJheNeural requires the OpenCC CLI on PATH")
        version = _opencc(executable, "--version").strip()
        conversion = {"config": "s2t.json", "opencc_version": version}
    requests = []
    for index, turn in enumerate(turns, 1):
        voice = voices[turn.speaker]
        matched = VOICE.fullmatch(voice)
        if matched is None:
            raise SpeechError("Edge verification needs a pinned Edge Neural short voice name with a two-letter language")
        locale = matched["locale"]
        normalize = voice == "zh-TW-YunJheNeural"
        effective = _taiwan_text(turn.text, executable) if normalize else turn.text
        spans = list(_splits(effective))
        if not spans:
            raise SpeechError("Edge verification input contains no speakable text")
        original_hash = digest_bytes(turn.text.encode("utf-8"))
        effective_hash = digest_bytes(effective.encode("utf-8"))
        for split, (start, end) in enumerate(spans, 1):
            text = effective[start:end]
            identifier = f"turn-{index:06d}-split-{split:06d}"
            source = {"turn": index, "split": split, "speaker": turn.speaker, "voice": voice, "locale": locale,
                      "asr_language": locale.split("-")[0], "rate": rate,
                      "start_char": start, "end_char": end, "original_text": turn.text[start:end],
                      "original_turn_sha256": original_hash, "effective_turn_sha256": effective_hash,
                      "conversion": conversion if normalize else None}
            context = {"id": identifier, "source": source, "client_version": client_version}
            requests.append(SpeechRequest(provider, {"input": text, "voice": voice, "rate": rate,
                                                     "boundary": boundary}, context))
    return EdgePlan(requests, voices, input_sha)


def _coverage_text(text: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFC", text)
                   if not char.isspace() and not unicodedata.category(char).startswith("P"))


def boundary_evidence(request: SpeechRequest, events: list[dict], frames: int | None, checksum: str) -> dict:
    """Check reported order and coverage against the independently decoded duration."""
    if not isinstance(events, list) or len(events) > MAX_BOUNDARIES:
        raise SpeechError("Invalid Edge boundary evidence")
    if any(not isinstance(event, dict) or set(event) != {"type", "offset", "duration", "text"}
           or event["type"] not in BOUNDARY_TYPES or not isinstance(event["text"], str)
           or len(event["text"]) > MAX_TEXT_BYTES or type(event["offset"]) is not int
           or type(event["duration"]) is not int for event in events):
        raise SpeechError("Invalid Edge boundary event")
    requested = request.fields["boundary"]
    kinds = list(dict.fromkeys(event["type"] for event in events))
    expected = _coverage_text(request.fields["input"])
    reported = _coverage_text("".join(event["text"] for event in events))
    prior_offset = -1
    prior_end = 0
    timing_ok = frames is not None
    for event in events:
        offset = event["offset"]
        end = offset + event["duration"]
        # Live Edge preset streams can overlap adjacent sentence timings by 50 ms.
        overlap = 500_000 if event["type"] == "SentenceBoundary" else 0
        timing_ok &= (offset > prior_offset and end > prior_end
                      and offset + overlap >= prior_end and event["duration"] > 0)
        prior_offset, prior_end = offset, end
    if frames is not None:
        timing_ok &= prior_end * RATE <= frames * 10_000_000
    if checksum == EMPTY_AUDIO_SHA256 and frames is None:
        status = "no_audio"
    elif frames is None:
        status = "invalid_audio"
    elif not events:
        status = "missing" if requested else "unsupported"
    elif len(kinds) != 1 or requested and kinds != [requested]:
        status = "unexpected_type"
    elif not timing_ok:
        status = "invalid_timing"
    elif reported != expected:
        status = "coverage_mismatch"
    else:
        status = "complete"
    return {"status": status, "requested_type": requested, "observed_types": kinds,
            "ticks_per_second": 10_000_000, "expected_chars": len(expected), "reported_chars": len(reported),
            "events": events, "native_audio_sha256": checksum}


def admits_asr(evidence: dict) -> bool:
    return evidence["status"] in ("complete", "unsupported")


def _fetch(request: SpeechRequest) -> tuple[bytes, list[dict]]:
    from md2audio import _collect_dialogue_stream, _is_retryable_dialogue_error

    fields = request.fields
    options = {"boundary": fields["boundary"]} if fields["boundary"] else {}
    try:
        comm = edge_tts.Communicate(fields["input"], fields["voice"], rate=fields["rate"], **options)
        return asyncio.run(asyncio.wait_for(_collect_dialogue_stream(comm, typed=True, max_bytes=MAX_AUDIO_BYTES),
                                            timeout=request.provider.timeout_seconds))
    except edge_tts.exceptions.NoAudioReceived:
        return b"", []
    except Exception as exc:
        status = getattr(exc, "status", None)
        permanent_http_error = isinstance(status, int) and 400 <= status < 500 and status != 429
        if not permanent_http_error and _is_retryable_dialogue_error(exc):
            raise VerificationDeferred("edge_temporarily_unavailable") from None
        raise SpeechError(f"Edge synthesis failed ({type(exc).__name__})") from None


def _native(request: SpeechRequest, cache: Path | None, offline: bool) -> tuple[bytes, list[dict]]:
    from md2audio import _load_cached_dialogue_turn, _write_cached_dialogue_turn

    identity = {"verified_edge_request": request.identity}
    if cache is None:
        return _fetch(request)
    cache.mkdir(mode=0o700, exist_ok=True)
    info = cache.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise SpeechError("Verified Edge candidate cache must be a private directory owned by the current user")
    with (cache / f"{request.key}.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise VerificationDeferred("concurrent_edge_candidate") from None
        hit = _load_cached_dialogue_turn(cache, identity)
        if hit is not None:
            return hit
        if offline:
            raise VerificationDeferred("offline_edge_candidate_cache_miss")
        audio, events = _fetch(request)
        _write_cached_dialogue_turn(cache, identity, audio, events, durable=True)
        return audio, events


def candidate(request: SpeechRequest, work: Path, cache: Path | None, offline: bool,
              ffmpeg: str) -> tuple[Audio | None, dict]:
    from md2audio import _mp3_duration_ticks

    mp3, events = _native(request, cache, offline)
    checksum = digest_bytes(mp3)
    snapshot = None
    native_ticks = _mp3_duration_ticks(mp3, strict=True) if len(mp3) <= MAX_AUDIO_BYTES else 0
    if native_ticks:
        source = work / "edge-candidate.mp3"
        source.write_bytes(mp3)
        wav = work / "edge-candidate.wav"
        try:
            convert_audio(ffmpeg, ["-f", "mp3", "-i", str(source), "-c:a", "pcm_s16le", str(wav)])
            audio = verify_wav(wav, RATE)
            if audio.frames * 10_000_000 == native_ticks * RATE:
                snapshot = audio
        except SpeechError:
            pass
    return snapshot, boundary_evidence(request, events, snapshot.frames if snapshot else None, checksum)


def validate_evidence(request: SpeechRequest, record: dict) -> bool:
    evidence = record["edge_boundary"]
    checksum = evidence["native_audio_sha256"]
    if not SHA256.fullmatch(checksum) or evidence != boundary_evidence(request, evidence["events"],
                                                                      record["frames"], checksum):
        raise ValueError
    return admits_asr(evidence)
