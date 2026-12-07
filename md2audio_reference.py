"""Prepare approved local reference clips for the Qwen Base speech profile."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import sys
import wave
from array import array
from dataclasses import dataclass
from pathlib import Path

from md2audio_speech import (
    QWEN_MAX_INPUT_CHARS,
    SHA256,
    Provider,
    SpeechError,
    SpeechRequest,
    checked_text,
    convert_audio,
    digest_file,
    preset_request,
    require_ffmpeg,
    tomllib,
)

LANGUAGES = {"zh": "Chinese", "en": "English"}
REFERENCE_SECONDS = (3, 15)
REFERENCE_RATES = (8000, 48000)
MAX_REFERENCE_BYTES = 4 * 1024 * 1024


def authorization(value) -> str:
    if (not isinstance(value, str) or not value or len(value) > 256 or value != value.strip()
            or not all(char.isprintable() for char in value)):
        raise SpeechError("A non-secret authorization_ref for the requested reference use is required")
    return value


def target_language(value) -> str:
    if not isinstance(value, str) or value not in LANGUAGES:
        raise SpeechError("Reference synthesis target_language must be zh or en")
    return value


@dataclass(frozen=True)
class Reference:
    audio_path: str
    sha256: str
    mode: str
    text: str | None


def parse_reference(value) -> Reference:
    if (not isinstance(value, dict) or
            set(value) - {"audio_path", "sha256", "mode", "text", "source_language"}):
        raise SpeechError("Expected a reference descriptor with audio_path, sha256 and mode")
    path = value.get("audio_path")
    if (not isinstance(path, str) or len(path) > 4096 or "\\" in path or ":" in path or
            not all(char.isprintable() for char in path) or
            any(part in ("", ".", "..") for part in path.split("/")) or
            Path(path).suffix.lower() not in (".wav", ".flac")):
        raise SpeechError("Reference audio_path must be a confined relative WAV or FLAC path")
    checksum = value.get("sha256")
    if not isinstance(checksum, str) or not SHA256.fullmatch(checksum):
        raise SpeechError("Reference sha256 must contain 64 lowercase hexadecimal characters")
    mode = value.get("mode")
    if mode not in ("xvector", "icl"):
        raise SpeechError("Reference mode must be xvector or icl")
    language = value.get("source_language")
    if language is not None and (
        not isinstance(language, str) or not re.fullmatch(r"[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*", language)
    ):
        raise SpeechError("Reference source_language must be a language tag or null")
    text = value.get("text")
    if mode == "icl":
        checked_text(text, QWEN_MAX_INPUT_CHARS, "Original reference text for ICL", qwen=True)
    elif text is not None:
        if not isinstance(text, str):
            raise SpeechError("Optional original reference text must be a string or null")
    return Reference(path, checksum, mode, text if mode == "icl" else None)


@dataclass(frozen=True)
class PreparedReference:
    wav: Path
    sha256: str
    frames: int
    rate: int


def _copy_verified(root: Path, reference: Reference, copy: Path) -> None:
    """Pin the exact file bytes without following untrusted path components."""
    parts = reference.audio_path.split("/")
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    digest = hashlib.sha256()
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor)
        with os.fdopen(fd, "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_REFERENCE_BYTES:
                raise SpeechError("Reference must be a nonempty regular file within the size limit")
            size = 0
            with copy.open("xb") as destination:
                while block := source.read(65536):
                    size += len(block)
                    if size > MAX_REFERENCE_BYTES:
                        raise SpeechError("Reference exceeds the size limit")
                    digest.update(block)
                    destination.write(block)
    finally:
        os.close(descriptor)
    if digest.hexdigest() != reference.sha256:
        raise SpeechError("Reference bytes do not match the declared sha256")


def _check_format(channels: int, bits: int, rate: int, frames: int) -> None:
    if channels not in (1, 2) or bits != 16 or not REFERENCE_RATES[0] <= rate <= REFERENCE_RATES[1]:
        raise SpeechError("Reference must be PCM16, mono or stereo, at 8–48 kHz")
    if not REFERENCE_SECONDS[0] * rate <= frames <= REFERENCE_SECONDS[1] * rate:
        raise SpeechError("Reference must be 3–15 seconds long")


def _check_wav(path: Path) -> tuple[int, int, int]:
    with path.open("rb") as file:
        header = file.read(12)
        if (len(header) != 12 or header[:4] != b"RIFF" or
                int.from_bytes(header[4:8], "little") + 8 != os.fstat(file.fileno()).st_size):
            raise SpeechError("Reference has an invalid WAV container size")
        file.seek(0)
        with wave.open(file, "rb") as stream:
            channels, width, rate, frames, _, _ = stream.getparams()
            _check_format(channels, width * 8, rate, frames)
            count = clipped = 0
            low, high = 32767, -32768
            while block := stream.readframes(32768):
                if len(block) % (channels * width):
                    raise SpeechError("Reference WAV is truncated")
                samples = array("h", block)
                if sys.byteorder != "little":
                    samples.byteswap()
                count += len(samples)
                clipped += samples.count(-32768) + samples.count(32767)
                low = min(low, min(samples))
                high = max(high, max(samples))
    if count != frames * channels:
        raise SpeechError("Reference WAV is truncated")
    if high - low < 64 or clipped * 5 >= count:
        raise SpeechError("Reference has no usable signal or excessive clipping")
    return channels, rate, frames


def _flac_format(path: Path) -> tuple[int, int, int]:
    # FLAC starts with a mandatory 34-byte STREAMINFO block.
    with path.open("rb") as source:
        header = source.read(42)
    if (len(header) != 42 or header[:4] != b"fLaC" or header[4] & 0x7f or
            header[5:8] != b"\x00\x00\x22"):
        raise SpeechError("Reference has invalid FLAC STREAMINFO")
    info = int.from_bytes(header[18:26], "big")
    rate = info >> 44
    channels = ((info >> 41) & 0x7) + 1
    bits = ((info >> 36) & 0x1f) + 1
    frames = info & ((1 << 36) - 1)
    _check_format(channels, bits, rate, frames)
    return channels, rate, frames


def prepare_reference(root: Path, reference: Reference, work: Path, ffmpeg: str | None,
                      prepared: dict[tuple[str, str], PreparedReference]) -> PreparedReference:
    key = (reference.audio_path, reference.sha256)
    if key in prepared:
        return prepared[key]
    stem = f"reference-{len(prepared)}"
    suffix = Path(reference.audio_path).suffix.lower()
    copied = work / (stem + suffix)
    wav = work / (stem + ".wav")
    try:
        _copy_verified(root, reference, copied)
        if suffix == ".flac":
            expected = _flac_format(copied)
            # The extra second bounds decoder output if STREAMINFO understates the length.
            convert_audio(ffmpeg or require_ffmpeg(), ["-f", "flac", "-i", str(copied), "-map", "0:a:0", "-map_metadata",
                                   "-1", "-t", "16", "-c:a", "pcm_s16le", str(wav)])
            copied.unlink()
            actual = _check_wav(wav)
            if actual != expected:
                raise SpeechError("Decoded reference does not match FLAC sample format and length")
        else:
            actual = _check_wav(wav)
        _, rate, frames = actual
        result = PreparedReference(wav, digest_file(wav), frames, rate)
    except (OSError, wave.Error, EOFError):
        raise SpeechError("Cannot open or decode the confined reference audio") from None
    prepared[key] = result
    return result


def reference_request(provider: Provider, text: str, language: str, approval: str,
                      reference: Reference, audio: PreparedReference, source: dict | None = None) -> SpeechRequest:
    if provider.profile != "qwen3-tts-base":
        raise SpeechError(f"Provider {provider.name} lacks the Qwen Base reference capability")
    checked_text(text, provider.max_input_chars, "Translated speech input", qwen=True)
    fields = {
        "model": provider.model, "input": text, "task_type": "Base",
        "language": LANGUAGES[language], "response_format": "wav",
        "x_vector_only_mode": reference.mode == "xvector",
    }
    if reference.mode == "icl":
        fields["ref_text"] = reference.text
    context = {
        "authorization_ref": approval,
        "authorization_scope": provider.authorization_scope,
        "mode": reference.mode,
        "original_reference_sha256": reference.sha256,
        "wire_reference_sha256": audio.sha256,
        "source": source,
    }
    request = SpeechRequest(provider, fields, context, audio.wav)
    # Validate the actual JSON plus base64 length during offline preparation.
    request.payload()
    return request


@dataclass(frozen=True)
class VoiceBinding:
    provider: str
    voice: str | Reference


@dataclass(frozen=True)
class SpeakerBindings:
    voices: dict[str, VoiceBinding]
    language: str | None
    approval: str | None


def load_speaker_bindings(path: Path) -> SpeakerBindings:
    try:
        with path.open("rb") as file:
            document = tomllib.load(file)
    except (OSError, ValueError):
        raise SpeechError("Cannot read speaker config as TOML") from None
    entries = document.get("speakers")
    if (set(document) - {"schema_version", "speakers", "target_language", "authorization_ref"}
            or type(document.get("schema_version", 2)) is not int or document.get("schema_version", 2) != 2
            or not isinstance(entries, dict) or not entries):
        raise SpeechError("Speaker config requires [speakers.NAME] tables")
    result = {}
    for name, entry in entries.items():
        if (not name.strip() or name.strip() in result or not isinstance(entry, dict)
                or set(entry) - {"provider", "voice", "reference"}
                or ("voice" in entry) == ("reference" in entry)):
            raise SpeechError("Speaker entry must have exactly one preset voice or reference descriptor")
        provider = entry.get("provider", "edge")
        if not isinstance(provider, str):
            raise SpeechError("Speaker provider must name a configured provider or edge")
        if "reference" in entry:
            if provider == "edge":
                raise SpeechError("Edge does not support reference audio")
            voice = parse_reference(entry["reference"])
        else:
            checked_text(entry["voice"], 256, "Speaker voice")
            voice = entry["voice"].strip()
        result[name.strip()] = VoiceBinding(provider, voice)
    if any(isinstance(binding.voice, Reference) for binding in result.values()):
        return SpeakerBindings(result, target_language(document.get("target_language")),
                               authorization(document.get("authorization_ref")))
    if "target_language" in document or "authorization_ref" in document:
        raise SpeechError("Reference-only speaker options require a reference descriptor")
    return SpeakerBindings(result, None, None)


def speaker_requests(turns, bindings: SpeakerBindings, providers, speed: float, root: Path,
                     work: Path, ffmpeg: str | None) -> list[SpeechRequest | None]:
    prepared = {}
    requests = []
    for turn in turns:
        binding = bindings.voices.get(turn.speaker)
        if binding is None:
            raise SpeechError("Speaker config is missing a dialogue speaker")
        if binding.provider == "edge":
            requests.append(None)
            continue
        provider = providers.get(binding.provider)
        if provider is None:
            raise SpeechError("Speaker config refers to an unconfigured provider")
        if isinstance(binding.voice, Reference):
            if speed != 1:
                raise SpeechError("This reference adapter supports only the default speed")
            audio = prepare_reference(root, binding.voice, work, ffmpeg, prepared)
            request = reference_request(provider, turn.text, bindings.language, bindings.approval,
                                        binding.voice, audio)
        else:
            request = preset_request(provider, turn.text, binding.voice, speed)
        requests.append(request)
    return requests
