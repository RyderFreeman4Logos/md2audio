"""Convert Markdown to audio, subtitles, and video with Edge or explicit offline TTS."""

import argparse
import asyncio
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from contextlib import aclosing, closing, nullcontext
from pathlib import Path
from typing import BinaryIO

import edge_tts

from md2audio_dialogue import (
    DialogueTurn,
    fetch_voices,
    load_speaker_config,
    parse_dialogue,
    resolve_auto_voice_map,
    resolve_config_voice_map,
)
from md2audio_pacing import EdgePacer, ordered_pairs

DEFAULT_VOICE = "zh-CN-YunyangNeural"
DEFAULT_SPEED = 1.0
_SRT_MAX_CHARS = 35
_SRT_MIN_CHARS = 10
_SRT_SPLIT_TARGET = 20
_TICKS_PER_SECOND = 10_000_000
_SYNTHESIS_READ_TIMEOUT_SECONDS = 60
_DIALOGUE_CACHE_SCHEMA_VERSION = 2
_DIALOGUE_RETRY_ATTEMPTS = 5
_DIALOGUE_MAX_RETRY_DELAY_SECONDS = 8
_DIALOGUE_TURN_TIMEOUT_SECONDS = 60
_AIOHTTP_RETRYABLE_ERROR_NAMES = frozenset({
    "ClientConnectionError",
    "ClientOSError",
    "ClientPayloadError",
    "ServerDisconnectedError",
    "ServerTimeoutError",
})


# ---------------------------------------------------------------------------
# Markdown stripping
# ---------------------------------------------------------------------------

def strip_markdown(text: str) -> str:
    """Remove markdown syntax, keeping readable plain text."""
    text = re.split(
        r"^#{1,6}\s*\**(?:引用的著作|参考文献|References?|Bibliography)\**\s*$",
        text, maxsplit=1, flags=re.MULTILINE | re.IGNORECASE,
    )[0]

    text = re.sub(r"```[\s\S]*?```", "", text)

    text = re.sub(r"^\|.*\|$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^[\s|:\-]+$", "", text, flags=re.MULTILINE)

    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)

    text = re.sub(r"^#{1,6}\s*\**(.+?)\**\s*$", r"\1", text, flags=re.MULTILINE)
    text = re.sub(r"\*{1,3}(.+?)\*{1,3}", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)

    text = re.sub(r"^\s*[\*\-]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.MULTILINE)

    text = re.sub(r"^---+$", "", text, flags=re.MULTILINE)
    text = re.sub(r"<[^>]+>", "", text)

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ---------------------------------------------------------------------------
# SRT subtitle generation
# ---------------------------------------------------------------------------

def _fmt_srt_time(ticks: int) -> str:
    """Convert 100-nanosecond ticks to SRT time format HH:MM:SS,mmm."""
    ms = ticks // 10_000
    s, ms = divmod(ms, 1000)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_eta(secs: float) -> str:
    s = int(secs)
    if s < 3600:
        return f"{s // 60}:{s % 60:02d}"
    h, rem = divmod(s, 3600)
    return f"{h}:{rem // 60:02d}:{rem % 60:02d}"


def _split_at_breaks(text: str) -> list[str]:
    """Split long text at clause-break punctuation, targeting _SRT_SPLIT_TARGET chars per chunk."""
    breaks = frozenset("，、；,;:：—")
    chunks: list[str] = []
    buf = ""

    for char in text:
        buf += char
        if len(buf) >= _SRT_SPLIT_TARGET and char in breaks:
            chunks.append(buf)
            buf = ""

    if buf:
        if chunks and len(buf) < _SRT_MIN_CHARS:
            chunks[-1] += buf
        else:
            chunks.append(buf)

    result: list[str] = []
    for chunk in (chunks or [text]):
        while len(chunk) > _SRT_MAX_CHARS * 2:
            result.append(chunk[:_SRT_MAX_CHARS])
            chunk = chunk[_SRT_MAX_CHARS:]
        result.append(chunk)
    return result


def build_quality_srt(boundaries: list[dict]) -> str:
    """Build well-segmented SRT from TTS boundary events.

    Each boundary (sentence or word) becomes one or more subtitle blocks.
    Long blocks are split at clause-break punctuation; short ones are
    merged with the next block to keep subtitle length moderate.
    """
    if not boundaries:
        return ""

    raw: list[tuple[int, int, str]] = []
    for b in boundaries:
        text = b["text"].strip()
        if not text:
            continue
        start, dur = b["offset"], b["duration"]
        if len(text) <= _SRT_MAX_CHARS:
            raw.append((start, start + dur, text))
        else:
            chunks = _split_at_breaks(text)
            total = len(text)
            pos = 0
            for chunk in chunks:
                t0 = start + int(dur * pos / total)
                pos += len(chunk)
                t1 = start + int(dur * pos / total)
                if chunk.strip():
                    raw.append((t0, t1, chunk.strip()))

    merged: list[tuple[int, int, str]] = []
    for s, e, text in raw:
        if merged and len(merged[-1][2]) < _SRT_MIN_CHARS:
            ps, _, pt = merged[-1]
            merged[-1] = (ps, e, pt + text)
        else:
            merged.append((s, e, text))

    parts: list[str] = []
    for idx, (s, e, text) in enumerate(merged, 1):
        parts.append(f"{idx}\n{_fmt_srt_time(s)} --> {_fmt_srt_time(e)}\n{text}\n")
    return "\n".join(parts)


def _write_srt(srt_path: Path, content: str) -> Path | None:
    """Atomically replace *srt_path* with this run's subtitles, if any."""
    if not content:
        srt_path.unlink(missing_ok=True)
        return None

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{srt_path.stem}.", suffix=f"{srt_path.suffix}.partial", dir=srt_path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as srt_file:
            srt_file.write(content)
        temporary.replace(srt_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return srt_path


# ---------------------------------------------------------------------------
# TTS synthesis
# ---------------------------------------------------------------------------

def synthesize(text: str, voice: str, speed: float, output: Path) -> list[dict]:
    """Atomically synthesize audio with a per-read timeout, returning boundary timing data."""
    rate = f"{int((speed - 1) * 100):+d}%"
    comm = edge_tts.Communicate(text, voice, rate=rate)

    total = len(text)
    chars = 0
    written = 0
    pct = -1
    bounds: list[dict] = []
    t0 = time.monotonic()

    async def collect_stream(audio_file: BinaryIO) -> None:
        nonlocal chars, written, pct
        async with aclosing(comm.stream()) as stream:
            while True:
                try:
                    chunk = await asyncio.wait_for(
                        anext(stream), timeout=_SYNTHESIS_READ_TIMEOUT_SECONDS,
                    )
                except StopAsyncIteration:
                    break
                if chunk["type"] == "audio":
                    audio_file.write(chunk["data"])
                    written += len(chunk["data"])
                elif chunk["type"] in ("WordBoundary", "SentenceBoundary"):
                    bounds.append({
                        "offset": chunk["offset"],
                        "duration": chunk["duration"],
                        "text": chunk.get("text", ""),
                    })
                    chars += len(chunk.get("text", ""))
                    p = min(int(chars / total * 100), 99) if total else 0
                    if p > pct:
                        pct = p
                        mb = written / (1024 * 1024)
                        elapsed = time.monotonic() - t0
                        eta = elapsed / pct * (100 - pct) if pct > 0 else 0
                        eta_s = f"~{_fmt_eta(eta)}" if pct > 0 else "?"
                        line = f"  [{pct:3d}%] {mb:.1f} MB  {_fmt_eta(elapsed)} / {eta_s}"
                        print(f"\r{line:<50}", end="", flush=True)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.stem}.", suffix=f"{output.suffix}.partial", dir=output.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as audio_file:
            asyncio.run(collect_stream(audio_file))
        temporary.replace(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    elapsed = time.monotonic() - t0
    line = f"  [100%] {written / (1024 * 1024):.1f} MB  total {_fmt_eta(elapsed)}"
    print(f"\r{line:<50}")
    return bounds


async def _collect_dialogue_stream(
    communication: edge_tts.Communicate, *, typed: bool = False, max_bytes: int | None = None,
) -> tuple[bytes, list[dict]]:
    """Collect one Edge stream while allowing its async exceptions to propagate."""
    audio_parts: list[bytes] = []
    boundaries: list[dict] = []
    size = 0
    async with aclosing(communication.stream()) as stream:
        async for chunk in stream:
            if chunk["type"] == "audio":
                size += len(chunk["data"])
                if max_bytes is not None and size > max_bytes:
                    raise ValueError("Edge stream exceeds the candidate size limit")
                audio_parts.append(chunk["data"])
            elif chunk["type"] in ("WordBoundary", "SentenceBoundary"):
                boundaries.append({
                    "offset": chunk["offset"],
                    "duration": chunk["duration"],
                    "text": chunk.get("text", ""),
                    **({"type": chunk["type"]} if typed else {}),
                })
                if typed and len(boundaries) > 4096:
                    raise ValueError("Edge stream exceeds the boundary count limit")
    return b"".join(audio_parts), boundaries


def synthesize_dialogue_segment(text: str, voice: str, speed: float) -> tuple[bytes, list[dict]]:
    """Synthesize one dialogue turn with exception propagation and a hard timeout."""
    rate = f"{int((speed - 1) * 100):+d}%"
    communication = edge_tts.Communicate(text, voice, rate=rate)
    return asyncio.run(asyncio.wait_for(
        _collect_dialogue_stream(communication), timeout=_DIALOGUE_TURN_TIMEOUT_SECONDS,
    ))


def _mp3_duration_ticks(audio: bytes, *, strict: bool = False) -> int:
    """Estimate MP3 duration from frame headers without requiring ffmpeg."""
    if audio.startswith(b"ID3") and len(audio) >= 10:
        tag_size = sum((byte & 0x7F) << (7 * (3 - index)) for index, byte in enumerate(audio[6:10]))
        position = min(10 + tag_size, len(audio))
    else:
        position = 0

    mpeg1_rates = (44_100, 48_000, 32_000)
    mpeg2_rates = (22_050, 24_000, 16_000)
    mpeg25_rates = (11_025, 12_000, 8_000)
    mpeg1_layer3_bitrates = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
    mpeg2_layer3_bitrates = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)
    seconds = 0.0
    while position + 4 <= len(audio):
        header = int.from_bytes(audio[position:position + 4], "big")
        if header >> 21 != 0x7FF:
            if strict:
                return 0
            position += 1
            continue
        version = (header >> 19) & 0b11
        layer = (header >> 17) & 0b11
        bitrate_index = (header >> 12) & 0b1111
        sample_rate_index = (header >> 10) & 0b11
        padding = (header >> 9) & 0b1
        if strict and (version != 2 or layer != 1 or bitrate_index != 6 or sample_rate_index != 1
                       or (header >> 6) & 0b11 != 3):
            return 0
        if version == 1 or layer != 1 or bitrate_index in (0, 15) or sample_rate_index == 3:
            if strict:
                return 0
            position += 1
            continue
        if version == 3:
            sample_rate = mpeg1_rates[sample_rate_index]
            bitrate = mpeg1_layer3_bitrates[bitrate_index]
            samples_per_frame = 1_152
            frame_size = 144 * bitrate * 1_000 // sample_rate + padding
        else:
            sample_rate = (mpeg2_rates if version == 2 else mpeg25_rates)[sample_rate_index]
            bitrate = mpeg2_layer3_bitrates[bitrate_index]
            samples_per_frame = 576
            frame_size = 72 * bitrate * 1_000 // sample_rate + padding
        if frame_size < 4 or position + frame_size > len(audio):
            if strict:
                return 0
            position += 1
            continue
        seconds += samples_per_frame / sample_rate
        position += frame_size
    return round(seconds * _TICKS_PER_SECOND) if not strict or position == len(audio) else 0


def _dialogue_segment_duration(boundaries: list[dict], audio: bytes) -> int:
    """Use the MP3 duration, falling back to the final boundary when unavailable."""
    audio_duration = _mp3_duration_ticks(audio)
    if audio_duration:
        return audio_duration

    boundary_duration = max(
        (int(boundary["offset"]) + int(boundary["duration"]) for boundary in boundaries),
        default=0,
    )
    if boundary_duration:
        return boundary_duration
    warnings.warn(
        "Dialogue turn had no usable timing data; later subtitle offsets may be inaccurate.",
        UserWarning,
        stacklevel=2,
    )
    return 0


def _dialogue_cache_dir() -> Path:
    """Return the XDG cache directory shared by resumable dialogue turns."""
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    cache_home = Path(xdg_cache) if xdg_cache else Path.home() / ".cache"
    return cache_home / "md2audio" / "dialogue" / "turns"


def _dialogue_turn_identity(turn: DialogueTurn, voice: str, speed: float) -> dict[str, object]:
    """Build the stable metadata used to validate one cached dialogue turn."""
    return {
        "speaker": turn.speaker,
        "voice": voice,
        "speed": float(speed),
        "text_sha256": hashlib.sha256(turn.text.encode("utf-8")).hexdigest(),
    }


def _dialogue_turn_manifest_path(cache_dir: Path, identity: dict[str, object]) -> Path:
    """Return the atomically published cache manifest path for one turn identity."""
    canonical_identity = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    cache_key = hashlib.sha256(canonical_identity.encode("utf-8")).hexdigest()
    return cache_dir / f"{cache_key}.json"


def _dialogue_audio_cache_path(cache_dir: Path, audio_sha256: str) -> Path:
    """Return the immutable content-addressed audio path named by its checksum."""
    return cache_dir / f"{audio_sha256}.mp3"


def _load_cached_dialogue_turn(
    cache_dir: Path, identity: dict[str, object],
) -> tuple[bytes, list[dict]] | None:
    """Load one valid cached turn, ignoring incomplete or corrupt cache entries."""
    try:
        metadata = json.loads(_dialogue_turn_manifest_path(cache_dir, identity).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(metadata, dict):
        return None
    boundaries = metadata.get("boundaries")
    audio_sha256 = metadata.get("audio_sha256")
    if (
        metadata.get("schema_version") != _DIALOGUE_CACHE_SCHEMA_VERSION
        or metadata.get("identity") != identity
        or not isinstance(audio_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", audio_sha256) is None
        or not isinstance(boundaries, list)
        or not all(isinstance(boundary, dict) for boundary in boundaries)
    ):
        return None
    try:
        audio = _dialogue_audio_cache_path(cache_dir, audio_sha256).read_bytes()
    except OSError:
        return None
    if "verified_edge_request" not in identity and (
        not audio or not all(
            type(item.get("offset")) is int and item["offset"] >= 0
            and type(item.get("duration")) is int and item["duration"] >= 0
            and isinstance(item.get("text"), str) for item in boundaries
        )
    ):
        return None
    if hashlib.sha256(audio).hexdigest() != audio_sha256:
        return None
    return audio, boundaries


def _write_cached_dialogue_turn(
    cache_dir: Path, identity: dict[str, object], audio: bytes, boundaries: list[dict], *, durable: bool = False,
) -> None:
    """Store immutable audio, then atomically publish the matching turn manifest."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    audio_sha256 = hashlib.sha256(audio).hexdigest()
    audio_path = _dialogue_audio_cache_path(cache_dir, audio_sha256)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{audio_path.stem}.", suffix=".mp3.partial", dir=cache_dir,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as audio_file:
            audio_file.write(audio)
            if durable:
                audio_file.flush()
                os.fsync(audio_file.fileno())
        temporary.replace(audio_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    metadata = {
        "schema_version": _DIALOGUE_CACHE_SCHEMA_VERSION,
        "identity": identity,
        "audio_sha256": audio_sha256,
        "boundaries": boundaries,
    }
    metadata_path = _dialogue_turn_manifest_path(cache_dir, identity)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{metadata_path.stem}.", suffix=".json.partial", dir=cache_dir,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as metadata_file:
            json.dump(metadata, metadata_file, ensure_ascii=False, sort_keys=True)
            if durable:
                metadata_file.flush()
                os.fsync(metadata_file.fileno())
        temporary.replace(metadata_path)
        if durable:
            fd = os.open(cache_dir, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _is_retryable_dialogue_error(error: Exception) -> bool:
    """Return whether an Edge/network failure is safe to retry on this turn."""
    if isinstance(error, PermissionError):
        return False
    if isinstance(error, TimeoutError):
        return True
    if isinstance(error, getattr(asyncio, "TimeoutError", ())):
        return True
    if isinstance(error, (ConnectionError, OSError)):
        return True
    error_type = type(error)
    if (
        error_type.__module__.startswith("aiohttp.")
        and error_type.__name__ in _AIOHTTP_RETRYABLE_ERROR_NAMES
    ):
        return True
    if (
        error_type.__module__ == "edge_tts.exceptions"
        and error_type.__name__ == "WebSocketError"
    ):
        return True
    status = getattr(error, "status", None)
    if status is None:
        status = getattr(error, "status_code", None)
    if isinstance(status, int) and (status == 429 or 500 <= status < 600):
        return True
    return bool(re.search(r"\b(?:429|5\d\d)\b", str(error)))


def _synthesize_dialogue_turn_with_retries(
    text: str, voice: str, speed: float, pacer: EdgePacer | None = None,
) -> tuple[bytes, list[dict]]:
    """Retry a turn, sharing each failure with peers before releasing its slot."""
    from md2audio_speech import _retry_delay

    for attempt in range(1, _DIALOGUE_RETRY_ATTEMPTS + 1):
        with pacer.attempt() if pacer else nullcontext() as recovering:
            try:
                audio, boundaries = synthesize_dialogue_segment(text, voice, speed)
                if not audio:
                    raise edge_tts.exceptions.NoAudioReceived("Empty Edge audio")
            except Exception as exc:
                status = getattr(exc, "status", None) or getattr(exc, "status_code", None)
                if isinstance(status, int) and 400 <= status < 500 and status != 429:
                    if pacer and status == 403:
                        pacer.cooldown(30)
                    raise
                interrupted = type(exc).__module__ == "edge_tts.exceptions" and type(exc).__name__ in {
                    "NoAudioReceived", "ConnectionClosedBeforeAudio", "IncompleteAudio",
                }
                if not (interrupted or _is_retryable_dialogue_error(exc)):
                    raise
                headers = getattr(exc, "headers", None)
                retry_after = headers.get("Retry-After") if headers else None
                delay = max(min(2 ** (attempt - 1), _DIALOGUE_MAX_RETRY_DELAY_SECONDS),
                            _retry_delay(retry_after, 0))
                if pacer:
                    pacer.cooldown(max(delay, 5) if math.isfinite(delay) else 300)
                if attempt == _DIALOGUE_RETRY_ATTEMPTS or delay > 300:
                    raise
                print(f"    transient failure ({exc}); retrying in {delay:g}s "
                      f"({attempt}/{_DIALOGUE_RETRY_ATTEMPTS})")
            else:
                if pacer and recovering:
                    pacer.recovered()
                return audio, boundaries
        if pacer:
            pacer.pause(delay)
        else:
            time.sleep(delay)
    raise AssertionError("dialogue retry loop exhausted without returning or raising")


def _prepare_dialogue_cache_dir(cache_dir: Path, required: bool = False) -> Path | None:
    """Return a writable cache directory, or disable caching before any network work."""
    descriptor: int | None = None
    temporary: Path | None = None
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(prefix=".md2audio-write-check.", dir=cache_dir)
        temporary = Path(temporary_name)
        os.close(descriptor)
        descriptor = None
        temporary.unlink()
    except OSError as exc:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        if required:
            raise RuntimeError("Resumable Edge synthesis requires a writable dialogue cache") from exc
        warnings.warn(
            f"Dialogue cache is unavailable at {cache_dir}: {exc}; continuing without cache. "
            "Use --no-cache to silence this warning.",
            UserWarning,
            stacklevel=2,
        )
        return None
    return cache_dir


def synthesize_dialogue(
    turns: list[DialogueTurn],
    voice_map: dict[str, str],
    speed: float,
    output: Path,
    *,
    cache_dir: Path | None = None,
    use_cache: bool = True,
    require_cache: bool = False,
) -> list[dict]:
    """Atomically synthesize, concatenate, and offset a resumable dialogue.

    Edge TTS returns identically encoded MP3 frames for each request, so the
    completed output is a sequential binary concatenation. The original output
    is retained unless every turn succeeds. Successful turns are cached by
    their text, speaker, voice, and speed unless ``use_cache`` is false.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    workers = os.environ.get("MD2AUDIO_EDGE_CONCURRENCY", "1")
    if workers not in {"1", "2"}:
        raise RuntimeError("MD2AUDIO_EDGE_CONCURRENCY must be 1 or 2")
    pacer = EdgePacer() if workers == "2" else None
    require_cache = require_cache or (pacer is not None and use_cache)
    turn_cache_dir = cache_dir or _dialogue_cache_dir() if use_cache else None
    if turn_cache_dir is not None:
        turn_cache_dir = _prepare_dialogue_cache_dir(turn_cache_dir, require_cache)
    if require_cache and turn_cache_dir is None:
        raise RuntimeError("Resumable Edge synthesis requires a writable dialogue cache")

    def render(index: int) -> tuple[bytes, list[dict]]:
        nonlocal turn_cache_dir
        turn = turns[index]
        voice = voice_map[turn.speaker]
        identity = _dialogue_turn_identity(turn, voice, speed)
        cache = turn_cache_dir
        label = f"  Turn {index + 1}/{len(turns)}: {turn.speaker} ({voice})"
        guard = (pacer.key(_dialogue_turn_manifest_path(cache, identity).stem)
                 if pacer and cache else nullcontext())
        # Notify duplicate waiters before releasing the lock on a failed key.
        with guard, pacer.stop_on_error() if pacer else nullcontext():
            if cache:
                hit = _load_cached_dialogue_turn(cache, identity)
                if hit is not None:
                    print(f"{label} [cache hit]")
                    return hit
            print(f"{label} [synthesizing]")
            try:
                audio, boundaries = _synthesize_dialogue_turn_with_retries(turn.text, voice, speed, pacer)
            except Exception as exc:
                raise RuntimeError(
                    f"Synthesis failed at turn {index + 1} for speaker {turn.speaker!r} "
                    f"with voice {voice!r}: {exc}"
                ) from exc
            if cache:
                try:
                    if require_cache:
                        _write_cached_dialogue_turn(cache, identity, audio, boundaries, durable=True)
                        if _load_cached_dialogue_turn(cache, identity) != (audio, boundaries):
                            raise RuntimeError(f"Could not verify checkpoint for turn {index + 1}")
                    else:
                        _write_cached_dialogue_turn(cache, identity, audio, boundaries)
                except OSError as exc:
                    if require_cache:
                        raise RuntimeError(f"Could not checkpoint turn {index + 1}: {exc}") from exc
                    warnings.warn(
                        f"Could not write dialogue cache at {cache}: {exc}; "
                        "continuing without cache. Use --no-cache to silence this warning.",
                        UserWarning, stacklevel=2,
                    )
                    turn_cache_dir = None
            return audio, boundaries

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.stem}.", suffix=f"{output.suffix}.partial", dir=output.parent,
    )
    temporary = Path(temporary_name)
    cumulative_duration = 0
    all_boundaries: list[dict] = []
    try:
        total = len(turns)
        batch = closing(ordered_pairs(total, render, pacer)) if pacer else nullcontext(map(render, range(total)))
        with os.fdopen(descriptor, "wb") as combined_audio, batch as results:
            for audio, boundaries in results:
                combined_audio.write(audio)
                for boundary in boundaries:
                    shifted = dict(boundary)
                    shifted["offset"] = int(shifted["offset"]) + cumulative_duration
                    all_boundaries.append(shifted)
                cumulative_duration += _dialogue_segment_duration(boundaries, audio)
        temporary.replace(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return all_boundaries


# ---------------------------------------------------------------------------
# Video generation
# ---------------------------------------------------------------------------

_CODEC_NVENC = ["-c:v", "hevc_nvenc", "-b:v", "0", "-cq", "30", "-preset", "p6"]
_CODEC_X264 = ["-c:v", "libx264", "-preset", "medium", "-crf", "23"]


def _nvenc_available() -> bool:
    """Check if hevc_nvenc encoder is listed by ffmpeg."""
    try:
        r = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True, text=True, timeout=5,
        )
        return "hevc_nvenc" in r.stdout
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def generate_video(audio: Path, video: Path, srt: Path | None = None) -> None:
    """Generate waveform video from audio, optionally burning in subtitles."""
    if not shutil.which("ffmpeg"):
        print("Error: ffmpeg not found", file=sys.stderr)
        sys.exit(1)

    filt = (
        "[0:a]showwaves=s=1280x720:mode=cline:rate=30"
        ":colors=0x4a90d9@0.8|0x7ec8e3@0.6:scale=sqrt[waves];"
        "color=c=0x1a1a2e:s=1280x720:r=30[bg];"
        "[bg][waves]overlay=shortest=1:format=auto,format=yuv420p[v]"
    )

    codecs_to_try = [_CODEC_NVENC, _CODEC_X264] if _nvenc_available() else [_CODEC_X264]

    for codec in codecs_to_try:
        cmd = [
            "ffmpeg", "-i", str(audio),
            "-filter_complex", filt,
            "-map", "[v]", "-map", "0:a",
            *codec,
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-y", str(video),
        ]
        print(f"  Encoding video ({codec[1]})...")
        t0_enc = time.monotonic()
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            print(f"  Encoded in {_fmt_eta(time.monotonic() - t0_enc)}")
            break
    else:
        print(f"ffmpeg error:\n{r.stderr[-500:]}", file=sys.stderr)
        sys.exit(1)

    if srt and srt.exists():
        print("  Burning subtitles...")
        t0_sub = time.monotonic()
        tmp = video.with_suffix(".tmp.mp4")
        sub_cmd = [
            "ffmpeg", "-i", str(video),
            "-vf", f"subtitles={srt}:force_style='FontSize=24,PrimaryColour=&Hffffff&'",
            "-c:a", "copy", "-y", str(tmp),
        ]
        r = subprocess.run(sub_cmd, capture_output=True, text=True)
        if r.returncode == 0:
            print(f"  Subtitles burned in {_fmt_eta(time.monotonic() - t0_sub)}")
            tmp.replace(video)
        else:
            print("  Warning: could not burn subtitles into video", file=sys.stderr)
            tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------

def _volume_multiplier(value: str) -> str:
    """Validate a decimal gain without rounding it through a binary float."""
    if re.fullmatch(r"[0-9]+(?:\.[0-9]{1,2})?", value) is None:
        raise argparse.ArgumentTypeError("volume must be nonnegative with at most two decimal places")
    return value


def _add_common(p: argparse.ArgumentParser, *, input_optional: bool = False, output_required: bool = False) -> None:
    """Register arguments shared by synth and bundle subcommands."""
    p.add_argument("input", type=Path, nargs="?" if input_optional else None,
                   help="Input file (markdown or plain text)")
    p.add_argument("-o", "--output", type=Path, required=output_required,
                   help="Output audio file" if output_required else "Output audio file (default: ~/w/<stem>.mp3)")
    g = p.add_argument_group("TTS")
    g.add_argument("--local-tts", action="store_true",
                   help="Offline TTS for synth and bundle requires --force-use-tts-model. Edge is recommended.")
    g.add_argument("--local-model", choices=("melo", "aishell3"),
                   help="Local model: melo (default, one voice) or aishell3 (174 voices)")
    g.add_argument("--voice",
                   help=f"Edge voice (default: {DEFAULT_VOICE}); local mode: speaker ID (default: 0)")
    g.add_argument("--volume", type=_volume_multiplier, metavar="MULTIPLIER",
                   help="Local mode only: nonnegative volume multiplier, up to two decimals (default: 2.00)")
    g.add_argument("--threads", type=int, metavar="N",
                   help="Local mode only: positive thread count (default: CPUs available to this process)")
    g.add_argument("--speed", type=float, default=DEFAULT_SPEED,
                   help=f"Speed multiplier (default: {DEFAULT_SPEED})")
    g = p.add_argument_group("Processing")
    g.add_argument("--no-strip", action="store_true",
                   help="Don't strip markdown formatting")
    g = p.add_argument_group("Multi-speaker dialogue")
    g.add_argument("--multi-speaker", action="store_true",
                   help="Parse line-start bold speaker labels and synthesize each turn")
    g.add_argument("--speaker-gender", choices=("male", "female"),
                   help="Automatic mode: required Edge voice gender")
    selectors = g.add_mutually_exclusive_group()
    selectors.add_argument("--speaker-locale",
                           help="Automatic mode: exact Edge voice locale, for example zh-CN")
    selectors.add_argument("--speaker-language",
                           help="Automatic mode: voice language, for example zh")
    g.add_argument("--seed", type=int,
                   help="Automatic mode: deterministic speaker-to-voice assignment seed")
    g.add_argument("--speaker-config", type=Path,
                   help="TOML file mapping each speaker label to a voice")
    g.add_argument("--no-cache", action="store_true",
                   help="Synthesize without reading or writing multi-speaker or external speech cache")


def _resolve(args, *, preview: bool = False, raw: str | None = None) -> tuple[Path, str]:
    """Validate input, resolve output path, read and process text."""
    if raw is None and not args.input.exists():
        print(f"Error: {args.input} not found", file=sys.stderr)
        sys.exit(1)
    out = args.output or Path.home() / "w" / f"{args.input.stem}.mp3"
    if not preview:
        out.parent.mkdir(parents=True, exist_ok=True)
    if raw is None:
        raw = args.input.read_text(encoding="utf-8")
    text = raw if args.no_strip else strip_markdown(raw)
    if not preview:
        print(f"Input:  {args.input} ({len(raw)} chars → {len(text)} after processing)")
    return out, text


def _resolve_dialogue(args, *, preview: bool = False, raw: str | None = None) -> tuple[Path, list[DialogueTurn]]:
    """Read, parse, and optionally strip a multi-speaker input document."""
    if raw is None and not args.input.exists():
        raise ValueError(f"Input file not found: {args.input}")
    out = args.output or Path.home() / "w" / f"{args.input.stem}.mp3"
    if raw is None:
        raw = args.input.read_text(encoding="utf-8")
    parsed_turns = parse_dialogue(raw)
    turns: list[DialogueTurn] = []
    for turn in parsed_turns:
        text = turn.text if args.no_strip else strip_markdown(turn.text)
        if not text:
            warnings.warn(
                f"Ignoring empty dialogue turn for speaker {turn.speaker!r} after Markdown processing.",
                UserWarning,
                stacklevel=2,
            )
            continue
        turns.append(DialogueTurn(turn.speaker, text))
    if not turns:
        raise ValueError("Multi-speaker input contains no speakable dialogue turns.")
    if not preview:
        print(
            f"Input:  {args.input} ({len(raw)} chars → "
            f"{sum(len(turn.text) for turn in turns)} across {len(turns)} turns)"
        )
    return out, turns


def _resolve_dialogue_voices(args, speakers: list[str]) -> dict[str, str]:
    """Choose dialogue voices from either strict TOML config or Edge metadata."""
    if args.speaker_config:
        config = load_speaker_config(args.speaker_config)
        if getattr(args, "edge_prewarm", False):
            pinned = {speaker: config[speaker] for speaker in speakers if speaker in config}
            return resolve_config_voice_map(speakers, pinned, None)
        try:
            voices = fetch_voices()
        except Exception as exc:
            warnings.warn(
                "Could not fetch the Edge voice list; proceeding with speaker config without "
                f"availability validation: {exc}",
                UserWarning,
                stacklevel=2,
            )
            voices = None
        return resolve_config_voice_map(speakers, config, voices)
    try:
        voices = fetch_voices()
    except Exception as exc:
        raise ValueError(
            f"Could not fetch the Edge voice list required for automatic speaker assignment: {exc}"
        ) from exc
    return resolve_auto_voice_map(
        speakers,
        voices,
        args.speaker_gender,
        locale=args.speaker_locale,
        language=args.speaker_language,
        seed=args.seed,
    )


def _prepare_multi_speaker(args) -> tuple[Path, list[DialogueTurn], dict[str, str]]:
    """Resolve all offline input and one-time voice selection before synthesis."""
    out, turns = _resolve_dialogue(args)
    voice_map = _resolve_dialogue_voices(
        args, list(dict.fromkeys(turn.speaker for turn in turns))
    )
    print("Speaker voices:")
    for speaker, voice in voice_map.items():
        print(f"  {speaker}: {voice}")
    return out, turns, voice_map


def _validate_multi_speaker_args(args, parser: argparse.ArgumentParser) -> None:
    """Reject dialogue selectors that are incomplete or would be ignored."""
    has_dialogue_selector = any((
        args.speaker_gender,
        args.speaker_locale,
        args.speaker_language,
        args.speaker_config,
        args.seed is not None,
        args.no_cache and not getattr(args, "verify", False),
    ))
    if not args.multi_speaker:
        if has_dialogue_selector:
            parser.error("--speaker-* options, --seed, and --no-cache require --multi-speaker")
        return
    if args.voice is not None:
        parser.error("--voice and --multi-speaker are mutually exclusive")
    if args.speaker_config:
        if any((args.speaker_gender, args.speaker_locale, args.speaker_language, args.seed is not None)):
            parser.error("--speaker-config cannot be combined with automatic speaker selectors")
        return
    if not args.speaker_gender:
        parser.error("automatic multi-speaker mode requires --speaker-gender")
    if bool(args.speaker_locale) == bool(args.speaker_language):
        parser.error("automatic multi-speaker mode needs exactly one of --speaker-locale or --speaker-language")


def _validate_local_tts_args(args, parser: argparse.ArgumentParser) -> None:
    """Reject local-only options and unsupported combinations before input IO."""
    if not args.local_tts:
        if args.threads is not None:
            parser.error("--threads requires --local-tts")
        if args.volume is not None:
            parser.error("--volume requires --local-tts")
        if args.local_model is not None:
            parser.error("--local-model requires --local-tts")
        return
    if args.threads is not None and args.threads <= 0:
        parser.error("local --threads must be a positive integer")
    if args.multi_speaker:
        parser.error("--local-tts does not support --multi-speaker")
    if args.voice is not None and re.fullmatch(r"[0-9]+", args.voice) is None:
        parser.error("local --voice must be a nonnegative numeric speaker ID")
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("local --speed must be finite and greater than zero")
    if args.voice is not None:
        try:
            sid = int(args.voice)
        except ValueError:
            parser.error("local --voice is too large to parse")
        speakers = 174 if args.local_model == "aishell3" else 1
        if sid >= speakers:
            parser.error(f"local model {args.local_model or 'melo'} supports speaker IDs 0–{speakers - 1}")


def _local_model_for_input(args, text: str) -> Path:
    """Validate local input and FFmpeg before lazily preparing the runtime and model."""
    from md2audio_local import LocalTTSError
    if "\x00" in text:
        raise LocalTTSError("Input contains a NUL character; remove it before local synthesis")
    if not text.strip():
        raise LocalTTSError("Input contains no speakable text")
    if shutil.which("ffmpeg") is None:
        raise LocalTTSError("ffmpeg not found on PATH; install FFmpeg before using --local-tts")
    from md2audio_models import ensure_model, ensure_native
    ensure_native()
    return ensure_model(args.local_model or "melo")


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def _external_input(args, *, preview: bool = False):
    from md2audio_reference import SpeakerBindings, VoiceBinding, load_speaker_bindings
    from md2audio_speech import load_providers

    providers = load_providers(args.provider_config)
    if args.multi_speaker:
        bindings = load_speaker_bindings(args.speaker_config)
        out, turns = _resolve_dialogue(args, preview=preview)
        root = args.speaker_config.parent
    else:
        out, text = _resolve(args, preview=preview)
        turns = [DialogueTurn("voice", text)]
        bindings = SpeakerBindings({"voice": VoiceBinding(args.provider, args.voice)}, None, None)
        root = args.input.parent

    speakers = list(dict.fromkeys(turn.speaker for turn in turns))
    if any(speaker not in bindings.voices for speaker in speakers):
        raise ValueError("Speaker config is missing a dialogue speaker")
    edge = {speaker: bindings.voices[speaker].voice for speaker in speakers
            if bindings.voices[speaker].provider == "edge"}
    return out, turns, bindings, providers, edge, root


def _external_preset(args) -> None:
    from md2audio_reference import speaker_requests
    from md2audio_speech import render_dialogue

    out, turns, bindings, providers, edge, root = _external_input(args)
    if edge:
        try:
            voices = fetch_voices()
        except Exception:
            warnings.warn("Could not fetch the Edge voice list; proceeding with speaker config",
                          UserWarning, stacklevel=2)
            voices = None
        resolve_config_voice_map(list(edge), edge, voices)
    if all(turn.speaker in edge for turn in turns):
        bounds = synthesize_dialogue(turns, edge, args.speed, out, use_cache=not args.no_cache)
    else:
        def render_edge(turn, voice, output):
            return synthesize_dialogue([turn], {turn.speaker: voice}, args.speed, output,
                                       use_cache=not args.no_cache)

        def prepare(work, ffmpeg):
            return speaker_requests(turns, bindings, providers, args.speed, root, work, ffmpeg)

        bounds = render_dialogue(turns, edge, out, use_cache=not args.no_cache,
                                 render_edge=render_edge, prepare=prepare)
    _external_extras(args, out, bounds)


def _external_extras(args, out: Path, bounds: list[dict]) -> None:
    srt = _write_srt(out.with_suffix(".srt"), build_quality_srt(bounds)) if args.srt else None
    if args.video:
        generate_video(out, out.with_suffix(".mp4"), srt)


def _cmd_verification(args) -> None:
    from md2audio_edge import prepare_edge
    from md2audio_segments import MAX_PLAN_BYTES, load_plan
    from md2audio_speech import digest_bytes
    from md2audio_verification import load_verification_config
    from md2audio_verified_plan import EXIT_CODES, render_verified_plan, validate_report

    try:
        config = load_verification_config(args.verification_config)
        if args.segment_plan:
            plan = load_plan(args.segment_plan, args.provider_config)
            out = args.output or Path.home() / "w" / f"{args.segment_plan.stem}.mp3"
        else:
            with args.input.open("rb") as file:
                original = file.read(MAX_PLAN_BYTES + 1)
            if len(original) > MAX_PLAN_BYTES:
                raise ValueError("Edge verification input exceeds the source file size limit")
            with io.TextIOWrapper(io.BytesIO(original), encoding="utf-8") as stream:
                raw = stream.read()
            if args.multi_speaker:
                out, turns = _resolve_dialogue(args, preview=True, raw=raw)
                voices = resolve_config_voice_map([turn.speaker for turn in turns],
                                                  load_speaker_config(args.speaker_config), None)
            else:
                out, text = _resolve(args, preview=True, raw=raw)
                turns = [DialogueTurn("voice", text)]
                voices = {"voice": args.voice or DEFAULT_VOICE}
            plan = prepare_edge(turns, voices, args.speed, digest_bytes(original))
        if args.command == "verify-report":
            print(json.dumps(validate_report(plan, out, args.verification_report, config)))
            return
        report = render_verified_plan(plan, out, args.verification_report, config,
                                      use_cache=not args.no_cache, offline=args.verify_offline,
                                      retries=args.max_verification_retries)
        print(json.dumps({key: report[key] for key in ("schema", "status", "job_sha256", "reason",
                                                       "resume_after_unix", "output")}))
        sys.exit(EXIT_CODES[report["status"]])
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


def _cmd_synth(args) -> None:
    """Synthesize audio, with optional SRT and video."""
    if getattr(args, "provider_config", None) is not None:
        try:
            plan_path = getattr(args, "segment_plan", None)
            if plan_path is None:
                _external_preset(args)
            else:
                from md2audio_segments import load_plan, render_plan
                plan = load_plan(plan_path, args.provider_config)
                out = args.output or Path.home() / "w" / f"{plan_path.stem}.mp3"
                bounds = render_plan(plan, out, use_cache=not args.no_cache)
                _external_extras(args, out, bounds)
                print(f"Saved:  {out}")
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        return
    if args.multi_speaker:
        try:
            out, turns, voice_map = _prepare_multi_speaker(args)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        srt_out = out.with_suffix(".srt") if args.srt else None

        print(f"Output: {out}")
        print("Synthesizing dialogue..." + (" (with subtitles)" if srt_out else ""))
        try:
            if getattr(args, "edge_prewarm", False):
                bounds = synthesize_dialogue(turns, voice_map, args.speed, out, require_cache=True)
            else:
                bounds = synthesize_dialogue(
                    turns, voice_map, args.speed, out, use_cache=not args.no_cache,
                )
        except (RuntimeError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        print(f"Audio:  {out.stat().st_size / (1024 * 1024):.1f} MB")

        if srt_out:
            srt_content = build_quality_srt(bounds)
            srt_out = _write_srt(srt_out, srt_content)
            if srt_out:
                print(f"SRT:    {srt_content.count(' --> ')} blocks → {srt_out}")

        if args.video:
            vp = out.with_suffix(".mp4")
            generate_video(out, vp, srt_out if srt_out and srt_out.exists() else None)
            if vp.exists():
                print(f"Video:  {vp.stat().st_size / (1024 * 1024):.1f} MB → {vp}")

        print("Done!")
        return

    out, text = _resolve(args)
    srt_out = out.with_suffix(".srt") if args.srt else None

    local = getattr(args, "local_tts", False)
    voice = args.voice or ("0" if local else DEFAULT_VOICE)
    print(f"Voice:  {voice} @ {args.speed}x")
    print(f"Output: {out}")
    print("Synthesizing..." + (" (with subtitles)" if srt_out else ""))

    if local:
        from md2audio_local import synthesize_local
        try:
            model_dir = _local_model_for_input(args, text)
            bounds = synthesize_local(text, model_dir, voice, args.speed, out, args.volume or "2.00",
                                      threads=args.threads)
        except RuntimeError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
    else:
        bounds = synthesize(text, voice, args.speed, out)
    print(f"Audio:  {out.stat().st_size / (1024 * 1024):.1f} MB")

    if srt_out:
        srt_content = build_quality_srt(bounds)
        srt_out = _write_srt(srt_out, srt_content)
        if srt_out:
            print(f"SRT:    {srt_content.count(' --> ')} blocks → {srt_out}")

    if args.video:
        vp = out.with_suffix(".mp4")
        generate_video(out, vp, srt_out if srt_out and srt_out.exists() else None)
        if vp.exists():
            print(f"Video:  {vp.stat().st_size / (1024 * 1024):.1f} MB → {vp}")

    print("Done!")


def _cmd_bundle(args) -> None:
    """Generate audio + SRT subtitles + waveform video in one step."""
    if args.multi_speaker:
        try:
            out, turns, voice_map = _prepare_multi_speaker(args)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        srt_path = out.with_suffix(".srt")
        vid_path = out.with_suffix(".mp4")

        print(f"Audio:  {out}")
        print(f"SRT:    {srt_path}")
        print(f"Video:  {vid_path}")

        print("\n[1/3] Synthesizing dialogue...")
        try:
            bounds = synthesize_dialogue(
                turns, voice_map, args.speed, out, use_cache=not args.no_cache,
            )
        except RuntimeError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        print(f"  {out.stat().st_size / (1024 * 1024):.1f} MB")

        print("\n[2/3] Generating subtitles...")
        srt_content = build_quality_srt(bounds)
        srt_path = _write_srt(srt_path, srt_content)
        if srt_path:
            print(f"  {srt_content.count(' --> ')} subtitle blocks")
        else:
            print("  Warning: no boundary data from TTS", file=sys.stderr)

        print("\n[3/3] Generating video...")
        generate_video(out, vid_path, srt_path)
        if vid_path.exists():
            print(f"  {vid_path.stat().st_size / (1024 * 1024):.1f} MB")

        print("\nDone!")
        return

    out, text = _resolve(args)
    srt_path = out.with_suffix(".srt")
    vid_path = out.with_suffix(".mp4")

    local = getattr(args, "local_tts", False)
    voice = args.voice or ("0" if local else DEFAULT_VOICE)
    print(f"Voice:  {voice} @ {args.speed}x")
    print(f"Audio:  {out}")
    print(f"SRT:    {srt_path}")
    print(f"Video:  {vid_path}")

    print("\n[1/3] Synthesizing audio...")
    if local:
        from md2audio_local import synthesize_local
        try:
            model_dir = _local_model_for_input(args, text)
            bounds = synthesize_local(text, model_dir, voice, args.speed, out, args.volume or "2.00",
                                      threads=args.threads)
        except RuntimeError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
    else:
        bounds = synthesize(text, voice, args.speed, out)
    print(f"  {out.stat().st_size / (1024 * 1024):.1f} MB")

    print("\n[2/3] Generating subtitles...")
    srt_content = build_quality_srt(bounds)
    srt_path = _write_srt(srt_path, srt_content)
    if srt_path:
        print(f"  {srt_content.count(' --> ')} subtitle blocks")
    else:
        print("  Warning: no boundary data from TTS", file=sys.stderr)

    print("\n[3/3] Generating video...")
    generate_video(out, vid_path, srt_path)
    if vid_path.exists():
        print(f"  {vid_path.stat().st_size / (1024 * 1024):.1f} MB")

    print("\nDone!")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _validate_external_args(args, parser) -> None:
    if args.provider_config is None or args.local_tts:
        parser.error("external speech requires --provider-config and conflicts with --local-tts")
    if args.segment_plan is not None:
        if any(value is not None for value in (
                args.input, args.voice, args.provider, args.threads, args.volume, args.local_model,
                args.speaker_config, args.speaker_gender, args.speaker_locale, args.speaker_language, args.seed
        )) or args.multi_speaker or args.no_strip or args.speed != DEFAULT_SPEED:
            parser.error("--segment-plan conflicts with text input, voice/speaker and preprocessing options")
        return
    if args.input is None:
        parser.error("external speech requires an input file or --segment-plan")
    if args.multi_speaker:
        if args.speaker_config is None or args.provider is not None:
            parser.error("external dialogue requires --speaker-config and conflicts with --provider")
        _validate_multi_speaker_args(args, parser)
    elif not args.provider or args.provider == "edge" or not args.voice:
        parser.error("external preset speech requires a configured --provider and --voice")
    elif any((args.speaker_config, args.speaker_gender, args.speaker_locale,
              args.speaker_language, args.seed is not None)):
        parser.error("speaker selectors require --multi-speaker")
    _validate_local_tts_args(args, parser)


def _add_external(parser) -> None:
    parser.add_argument("--segment-plan", type=Path, help="Ordered reference-conditioned speech plan (JSON)")
    parser.add_argument("--provider-config", type=Path, help="TOML configuration for external speech providers")
    parser.add_argument("--provider", help="Configured external provider for single-voice synthesis")


def _validate_verification_input(args, parser) -> None:
    if args.segment_plan:
        _validate_external_args(args, parser)
        return
    if args.input is None or args.provider_config or args.provider is not None or args.local_tts:
        parser.error("Verification requires Edge preset input or an explicit reference segment plan")
    if args.multi_speaker and args.speaker_config is None:
        parser.error("Verified Edge dialogue requires pinned voices in --speaker-config")
    _validate_local_tts_args(args, parser)
    _validate_multi_speaker_args(args, parser)


def _external_json(args) -> None:
    import json
    from md2audio_segments import capabilities, load_plan, preview_plan, preview_turns, voice_catalog

    try:
        if args.command == "capabilities":
            result = capabilities()
        elif args.command == "voices":
            result = voice_catalog(args.provider_config, args.speaker_config)
        elif args.segment_plan is not None:
            result = preview_plan(load_plan(args.segment_plan, args.provider_config), use_cache=not args.no_cache)
        else:
            _, turns, bindings, providers, _, root = _external_input(args, preview=True)
            result = preview_turns(turns, bindings, providers, root, args.speed, use_cache=not args.no_cache)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    _commands = {"synth", "bundle", "capabilities", "plan", "voices", "verify-report"}
    if len(sys.argv) > 1 and sys.argv[1] not in _commands | {"-h", "--help"}:
        sys.argv.insert(1, "synth")

    top = argparse.ArgumentParser(
        prog="md2audio",
        description="Convert markdown/text to audio, subtitles, and video.",
    )
    sub = top.add_subparsers(dest="command")

    sp = sub.add_parser("synth", allow_abbrev=False, help="Synthesize audio (default when omitted)")
    _add_common(sp, input_optional=True)
    _add_external(sp)
    sp.add_argument("--edge-prewarm", action="store_true",
                    help="Cache pinned dialogue turns without a voice-list lookup; require durable checkpoints")
    verification = sp.add_argument_group("Speech verification")
    verification.add_argument("--verify", action="store_true", help="Verify synthesized speech with Groq ASR")
    verification.add_argument("--free-tier-only", action="store_true",
                              help="Require an externally assured free Groq account and local quotas")
    verification.add_argument("--verification-config", type=Path, help="TOML for opt-in speech verification")
    verification.add_argument("--verification-report", type=Path, help="Private JSON verification report")
    verification.add_argument("--max-verification-retries", type=int,
                              help="Extra synthesis candidates per mismatching segment (default: 2)")
    verification.add_argument("--verify-offline", action="store_true",
                              help="Replay cached native and ASR evidence without provider requests")
    g = sp.add_argument_group("Extras")
    g.add_argument("--srt", action="store_true", help="Also generate SRT subtitles")
    g.add_argument("--video", action="store_true", help="Also generate MP4 video")

    bp = sub.add_parser("bundle", allow_abbrev=False, help="Generate audio + SRT + video in one step")
    _add_common(bp)
    for parser in (sp, bp):
        parser.add_argument("--force-use-tts-model", action="store_true",
                            help="Confirm --local-tts despite poor audio quality and pronunciation risks")

    cp = sub.add_parser("capabilities", help="Print supported providers and audio capabilities as JSON")
    cp.add_argument("--json", action="store_true", help="Output JSON (default)")
    pp = sub.add_parser("plan", help="Validate and preview external requests offline as JSON")
    _add_common(pp, input_optional=True)
    _add_external(pp)
    pp.add_argument("--json", action="store_true", help="Output JSON (default)")
    vp = sub.add_parser("voices", help="Print the explicitly configured voice catalog as JSON")
    vp.add_argument("--provider-config", type=Path, required=True)
    vp.add_argument("--speaker-config", type=Path, required=True)
    vp.add_argument("--json", action="store_true", help="Output JSON (default)")

    vr = sub.add_parser("verify-report", help="Validate an ASR-consistent report and MP3 offline")
    _add_common(vr, input_optional=True, output_required=True)
    _add_external(vr)
    vr.add_argument("--verification-config", type=Path, required=True)
    vr.add_argument("--verification-report", type=Path, required=True)

    args = top.parse_args()
    if args.command in ("synth", "bundle"):
        if args.local_tts and not args.force_use_tts_model:
            print("warning: 音质可能非常差，建议使用edge tts，而且tts 模型念错的概率比edge还大。"
                  "\n如确需使用本地模型，请同时添加 --local-tts 和 --force-use-tts-model。",
                  file=sys.stderr)
            sys.exit(2)
        if args.force_use_tts_model and not args.local_tts:
            top.error("--force-use-tts-model requires --local-tts")
    if args.command == "verify-report":
        if args.no_cache:
            top.error("verify-report does not use the synthesis cache")
        _validate_verification_input(args, top)
        _cmd_verification(args)
        return
    if args.command == "plan":
        if args.output is not None:
            top.error("plan previews do not accept --output")
        _validate_external_args(args, top)
    if args.command in ("capabilities", "plan", "voices"):
        _external_json(args)
        return

    if args.command == "synth":
        if args.edge_prewarm and (
            not (args.multi_speaker and args.speaker_config and args.no_strip and args.output)
            or args.no_cache or args.local_tts or args.provider_config or args.provider is not None
            or args.segment_plan or args.verify or args.srt or args.video
        ):
            top.error("--edge-prewarm requires cached Edge --multi-speaker --speaker-config "
                      "--no-strip -o without external, verification or media extras")
        if args.verify:
            from md2audio_verified_plan import MAX_RETRIES

            if not (args.free_tier_only and args.verification_config and args.verification_report):
                top.error("--verify requires --free-tier-only, --verification-config and --verification-report")
            if args.srt or args.video:
                top.error("Verified output does not support --srt or --video")
            if args.verify_offline and args.no_cache:
                top.error("--verify-offline conflicts with --no-cache")
            if args.max_verification_retries is None:
                args.max_verification_retries = 2
            if not 0 <= args.max_verification_retries <= MAX_RETRIES:
                top.error(f"--max-verification-retries must be in 0..{MAX_RETRIES}")
            _validate_verification_input(args, top)
            _cmd_verification(args)
            return
        elif (args.free_tier_only or args.verification_config or args.verification_report or args.verify_offline
              or args.max_verification_retries is not None):
            top.error("Verification options require --verify")
        if any((args.segment_plan, args.provider_config, args.provider is not None)):
            _validate_external_args(args, top)
            _cmd_synth(args)
            return
        if args.input is None:
            top.error("synth requires an input file or --segment-plan")

    if args.command is not None:
        _validate_local_tts_args(args, top)
        _validate_multi_speaker_args(args, top)
    if args.command == "synth":
        _cmd_synth(args)
    elif args.command == "bundle":
        _cmd_bundle(args)
    else:
        top.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
