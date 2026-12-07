"""Validate, preview and synthesize ordered per-segment reference plans."""

from __future__ import annotations

import asyncio
import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

from md2audio_reference import (
    LANGUAGES,
    MAX_REFERENCE_BYTES,
    REFERENCE_RATES,
    REFERENCE_SECONDS,
    Reference,
    authorization,
    load_speaker_bindings,
    parse_reference,
    prepare_reference,
    reference_request,
    speaker_requests,
    target_language,
)
from md2audio_speech import (
    MAX_WAV_BYTES,
    QWEN_MAX_BODY_BYTES,
    QWEN_MAX_INPUT_CHARS,
    Provider,
    SpeechError,
    SpeechRequest,
    assemble_audio,
    cache_directory,
    cached_audio,
    digest_bytes,
    load_providers,
    require_ffmpeg,
    synthesize_requests,
)

SCHEMA = "md2audio.segment-plan.v1"
MAX_PLAN_BYTES = 16 * 1024 * 1024
INTERVAL_FIELDS = ("start_ms", "end_ms", "reference_start_ms", "reference_end_ms")


@dataclass(frozen=True)
class Segment:
    id: str
    text: str
    reference: Reference
    source: dict[str, int]


@dataclass(frozen=True)
class Plan:
    root: Path
    provider: Provider
    language: str
    approval: str
    segments: list[Segment]
    file_sha256: str


def _json_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON keys")
    return obj


def _bad_constant(_):
    raise ValueError("non-JSON constant")


def _interval(value) -> dict[str, int]:
    if (not isinstance(value, dict) or set(value) != set(INTERVAL_FIELDS) or
            any(type(item) is not int or not 0 <= item <= 2**63 - 1 for item in value.values())):
        raise SpeechError("Source requires four nonnegative integer millisecond coordinates")
    start, end, ref_start, ref_end = (value[field] for field in INTERVAL_FIELDS)
    if not start <= ref_start < ref_end <= end:
        raise SpeechError("Reference interval must be inside its source span")
    return value


def load_plan(path: Path, config: Path) -> Plan:
    try:
        with path.open("rb") as file:
            raw = file.read(MAX_PLAN_BYTES + 1)
        if len(raw) > MAX_PLAN_BYTES:
            raise SpeechError("Segment plan exceeds the JSON size limit")
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_json_object, parse_constant=_bad_constant)
    except (OSError, ValueError, RecursionError):
        raise SpeechError("Cannot read a UTF-8 JSON plan with unique object keys") from None
    if (not isinstance(data, dict) or
            set(data) - {"schema", "provider", "target_language", "authorization_ref", "segments", "provenance"} or
            data.get("schema") != SCHEMA or data.get("provider") != "local_hq"):
        raise SpeechError(f"Expected a {SCHEMA} plan for provider local_hq")
    language = target_language(data.get("target_language"))
    approval = authorization(data.get("authorization_ref"))
    provider = load_providers(config).get("local_hq")
    if provider is None or provider.profile != "qwen3-tts-base":
        raise SpeechError("Segment plans require providers.local_hq with the qwen3-tts-base profile")
    if not isinstance(data.get("segments"), list) or not data["segments"]:
        raise SpeechError("Segment plan must contain a nonempty segments array")
    segments = []
    ids = set()
    for index, entry in enumerate(data["segments"], 1):
        try:
            if (not isinstance(entry, dict) or
                    set(entry) - {"id", "text", "reference", "source", "speaker", "speaker_label", "provenance"}):
                raise SpeechError("Unrecognized segment fields")
            identifier = entry.get("id")
            if (not isinstance(identifier, str) or
                    not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", identifier) or identifier in ids):
                raise SpeechError("Segment id must be a unique stable identifier")
            reference = parse_reference(entry.get("reference"))
            source = _interval(entry.get("source"))
            ids.add(identifier)
            segments.append(Segment(identifier, entry.get("text"), reference, source))
        except SpeechError as exc:
            raise SpeechError(f"Segment {index}: {exc}") from None
    return Plan(path.parent, provider, language, approval, segments, digest_bytes(raw))


def _prepare(plan: Plan, work: Path, ffmpeg: str | None) -> list[SpeechRequest]:
    prepared = {}
    requests = []
    for segment in plan.segments:
        try:
            audio = prepare_reference(plan.root, segment.reference, work, ffmpeg, prepared)
            duration = segment.source["reference_end_ms"] - segment.source["reference_start_ms"]
            if abs(audio.frames * 1000 - duration * audio.rate) > audio.rate:
                raise SpeechError("Reference audio duration does not match its declared interval")
            requests.append(reference_request(plan.provider, segment.text, plan.language, plan.approval,
                                              segment.reference, audio, segment.source))
        except SpeechError as exc:
            raise SpeechError(f"Segment {segment.id}: {exc}") from None
    return requests


def render_plan(plan: Plan, output: Path, *, use_cache: bool) -> list[dict]:
    if output.suffix.lower() != ".mp3":
        raise SpeechError("Segment plan output must have an .mp3 extension")
    ffmpeg = require_ffmpeg()
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = cache_directory() if use_cache else None
    with tempfile.TemporaryDirectory(prefix=".speech-", dir=output.parent) as directory:
        work = Path(directory)
        requests = _prepare(plan, work, ffmpeg)
        audio = asyncio.run(synthesize_requests({request.key: request for request in requests}, work, cache))
        ordered = [(segment.text, audio[request.key], None)
                   for segment, request in zip(plan.segments, requests)]
        return assemble_audio(ordered, output, work, ffmpeg, comment="Reference-conditioned translated speech")


def _cache_status(request: SpeechRequest, cache: Path | None) -> str:
    if cache is None:
        return "disabled"
    return "hit" if cached_audio(request, cache) else "pending"


def preview_turns(turns, bindings, providers, root: Path, speed: float, *, use_cache: bool) -> dict:
    cache = cache_directory() if use_cache else None
    with tempfile.TemporaryDirectory(prefix="md2audio-plan-") as directory:
        requests = speaker_requests(turns, bindings, providers, speed, root, Path(directory), None)
        result = []
        for index, (turn, request) in enumerate(zip(turns, requests), 1):
            binding = bindings.voices[turn.speaker]
            entry = {"turn": index, "speaker": turn.speaker, "provider": binding.provider}
            if request is None:
                entry.update(voice=binding.voice, timing="provider-boundaries", cache="edge-legacy")
            else:
                entry.update(model=request.provider.model, model_revision=request.provider.model_revision,
                             timing="measured-segments", cache=_cache_status(request, cache),
                             request_key=request.key, reference=request.context)
                if request.context is None:
                    entry["voice"] = binding.voice
            result.append(entry)
        return {"schema": "md2audio.turn-preview.v1", "turns": result}


def voice_catalog(config: Path, speakers: Path) -> dict:
    providers = load_providers(config)
    bindings = load_speaker_bindings(speakers)
    catalog = {}
    for speaker, binding in bindings.voices.items():
        name = binding.provider
        provider = providers.get(name)
        if name != "edge" and provider is None:
            raise SpeechError("Speaker config refers to an unconfigured provider")
        preset = isinstance(binding.voice, str)
        if provider is not None and preset != (provider.profile == "preset"):
            raise SpeechError("Configured voice descriptor does not match its provider profile")
        entry = {"provider": name, "profile": provider.profile if provider else "edge"}
        if preset:
            entry["voice"] = binding.voice
        else:
            entry["reference_mode"] = binding.voice.mode
        catalog[speaker] = entry
    return {"schema": "md2audio.voice-catalog.v1", "speakers": catalog}


def preview_plan(plan: Plan, *, use_cache: bool) -> dict:
    cache = cache_directory() if use_cache else None
    with tempfile.TemporaryDirectory(prefix="md2audio-plan-") as directory:
        requests = _prepare(plan, Path(directory), None)
        return {
            "schema": "md2audio.segment-preview.v1",
            "plan_file_sha256": plan.file_sha256,
            "provider": plan.provider.name,
            "profile": plan.provider.profile,
            "model": plan.provider.model,
            "model_revision": plan.provider.model_revision,
            "target_language": plan.language,
            "authorization_ref": plan.approval,
            "timing": "measured-segments",
            "segments": [
                {"id": segment.id, "request_key": request.key,
                 "text_sha256": digest_bytes(request.fields["input"].encode("utf-8")),
                 "cache": _cache_status(request, cache),
                 "reference": request.context}
                for segment, request in zip(plan.segments, requests)
            ],
        }


def capabilities() -> dict:
    from md2audio_edge import MODE
    from md2audio_verification import EDGE_POLICY, MODEL, POLICY, REPORT_SCHEMA
    from md2audio_verified_plan import EXIT_CODES, MAX_RETRIES

    return {
        "schema": "md2audio.capabilities.v1",
        "segment_plan_schema": SCHEMA,
        "verification": {
            "modes": ["segment-plan", MODE], "profile": "free-tier-only", "strict": True,
            "provider": "groq", "model": MODEL, "policy": POLICY, "report_schema": REPORT_SCHEMA,
            "mode_policies": {"segment-plan": POLICY, MODE: EDGE_POLICY},
            "config_schema_version": 1, "default_api_key_env": "GROQ_API_KEY",
            "required_flags": ["--verify", "--free-tier-only", "--verification-config", "--verification-report"],
            "offline_flag": "--verify-offline", "validation_command": "verify-report",
            "max_verification_retries": MAX_RETRIES, "exit_codes": EXIT_CODES,
        },
        "provider_config_schema_version": 2,
        "profiles": {
            "edge": {"voice": "preset", "serialized": True},
            "legacy-local": {"voice": "preset", "single_voice": True},
            "preset": {"transport": "openai-speech", "reference": False,
                       "provider_presets": "explicit-configuration", "speed": 1},
            "qwen3-tts-base": {
                "transport": "openai-speech", "speed": 1, "bearer_token_required": True,
                "languages": LANGUAGES, "max_input_chars": QWEN_MAX_INPUT_CHARS,
                "max_request_bytes": QWEN_MAX_BODY_BYTES,
                "accepted_c0_controls": ["tab", "carriage-return", "line-feed"],
                "reference": {
                    "input_formats": ["wav-pcm16", "flac-pcm16"], "wire_format": "wav-pcm16",
                    "duration_seconds": list(REFERENCE_SECONDS), "sample_rate_hz": list(REFERENCE_RATES),
                    "channels": [1, 2], "max_bytes": MAX_REFERENCE_BYTES,
                    "modes": {"xvector": {"requires_original_text": False},
                              "icl": {"requires_original_text": True, "max_original_text_chars": QWEN_MAX_INPUT_CHARS}},
                    "authorization_ref_required": True, "voice_registration": False,
                },
                "output": {"format": "wav-pcm16", "sample_rate_hz": 24000, "channels": 1,
                           "max_bytes": MAX_WAV_BYTES},
                "response_revision": "verify-if-present-configured-pin-otherwise",
            },
        },
    }
