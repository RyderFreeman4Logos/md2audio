"""Strict verification and publication for ordered speech from either adapter."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import shutil
import stat
import tempfile
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import md2audio_edge as edge
from md2audio_segments import Plan, _bad_constant, _json_object, _prepare
from md2audio_speech import (
    SHA256, Audio, SpeechError, SpeechRequest, assemble_audio, cache_directory, cached_audio,
    canonical_json, convert_audio, digest_bytes, digest_file, require_ffmpeg, synthesize_requests, verify_wav,
)
from md2audio_verification import (
    EDGE_POLICY, ENDPOINT, MAX_TRANSCRIPT, OPTIONS, POLICY, REPORT_SCHEMA, GroqVerifier, VerificationConfig,
    VerificationDeferred, compare_text,
)

__all__ = ["render_verified_plan", "validate_report"]

VERIFIED = "verified_asr_consistent"
EXIT_CODES = {VERIFIED: 0, "failed": 1, "unresolved": 3, "deferred": 4}
MAX_RETRIES = 8
MAX_REPORT_BYTES = 256 * 1024 * 1024


def _hash(value) -> str:
    return digest_bytes(canonical_json(value))


def _prepare_job(plan: Plan | edge.EdgePlan, work: Path, ffmpeg: str, config: VerificationConfig):
    if isinstance(plan, edge.EdgePlan):
        requests = plan.requests
        ids = [request.context["id"] for request in requests]
        provider = requests[0].provider
        file_binding = {"input_file_sha256": plan.input_file_sha256}
        mode = {"synthesis_mode": edge.MODE, "voice_map": plan.voice_map, **file_binding}
        tts = {"provider": provider.name, "model": provider.model, "model_revision": None,
               "client": "edge-tts", "client_version": requests[0].context["client_version"]}
        languages = plan.languages
        language = next(iter(languages)) if len(languages) == 1 else None
        policy = EDGE_POLICY
    else:
        requests = _prepare(plan, work, ffmpeg)
        ids = [segment.id for segment in plan.segments]
        file_binding = {"plan_file_sha256": plan.file_sha256}
        mode = {}
        tts = {"provider": plan.provider.name, "model": plan.provider.model,
               "model_revision": plan.provider.model_revision}
        language = plan.language
        policy = POLICY
    segments = [
        {"id": identifier, "text_sha256": digest_bytes(request.fields["input"].encode("utf-8")),
         "request_key": request.key}
        for identifier, request in zip(ids, requests, strict=True)
    ]
    manifest = {"plan_sha256": _hash(segments),
                "text_sha256": _hash([[item["id"], request.fields["input"]]
                                      for item, request in zip(segments, requests, strict=True)]),
                "tts": tts,
                "asr": {"provider": "groq", "endpoint": ENDPOINT, "options": OPTIONS,
                        "language": language, "authorization_namespace": config.authorization_namespace},
                "policy": policy, **mode}
    return requests, {**manifest, "job_sha256": _hash(manifest)}, segments, file_binding


def _retry_request(request: SpeechRequest, segment_id: str, attempt: int) -> SpeechRequest:
    if attempt == 0:
        return request
    # Only the cache identity changes. Wire text, reference, model and queue stay identical.
    return replace(request, cache_variant=f"verification-v1/{segment_id}/{attempt}")


def _native(requests: list[SpeechRequest], work: Path, cache: Path | None, offline: bool) -> dict[str, Audio]:
    unique = {request.key: request for request in requests}
    if not offline:
        return asyncio.run(synthesize_requests(unique, work, cache))
    return {key: audio for key, request in unique.items() if (audio := cached_audio(request, cache))}


def _read_report(path: Path) -> dict | None:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077
                or info.st_size > MAX_REPORT_BYTES):
            raise SpeechError("Verification report must be a bounded private regular file")
        try:
            raw = file.read(MAX_REPORT_BYTES + 1)
            if len(raw) > MAX_REPORT_BYTES:
                raise ValueError
            data = json.loads(raw, object_pairs_hook=_json_object, parse_constant=_bad_constant)
        except (ValueError, RecursionError):
            raise SpeechError("Invalid verification report JSON") from None
        if not isinstance(data, dict) or data.get("schema") != REPORT_SCHEMA:
            raise SpeechError("Unrecognized verification report schema")
        return data


def _sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_report(path: Path, report: dict, *, replace_previous: bool) -> None:
    data = canonical_json(report) + b"\n"
    if len(data) > MAX_REPORT_BYTES:
        raise SpeechError("Verification report exceeds the size limit")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".verification-", delete=False) as file:
        pending = Path(file.name)
        try:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
            if replace_previous:
                pending.replace(path)
            else:
                os.link(pending, path)
            _sync_dir(path.parent)
        finally:
            pending.unlink(missing_ok=True)


def _selected(segments: list[dict]) -> list[dict]:
    return [{"id": item["id"], "audio_sha256": item["selected_audio_sha256"],
             "text_sha256": item["text_sha256"], "start_frame": item["start_frame"], "end_frame": item["end_frame"]}
            for item in segments]


def _metrics(segments: list[dict]) -> dict:
    selected = [candidate["comparison"] for item in segments for candidate in item["candidates"]
                if candidate["attempt"] == item.get("selected_attempt")]
    result = {}
    for name in ("cer", "wer"):
        records = [record[name] for record in selected if record[name] is not None]
        distance = sum(record["distance"] for record in records)
        count = sum(record["reference_count"] for record in records)
        result[name] = {"distance": distance, "reference_count": count, "rate": distance / count} if count else None
    return result


def _comparison_options(manifest: dict, request: SpeechRequest) -> tuple[str, str | None]:
    if manifest.get("synthesis_mode") == edge.MODE:
        source = request.context["source"]
        return source["asr_language"], source["locale"]
    return manifest["asr"]["language"], None


def _validate(report: dict, output: Path, manifest: dict, segments: list[dict],
              requests: list[SpeechRequest]) -> None:
    """Reconcile the report with the exact plan, selected evidence and existing output."""
    if (report.get("status") != VERIFIED or any(report.get(key) != val for key, val in manifest.items())
            or not isinstance(report.get("segments"), list) or len(report["segments"]) != len(segments)):
        raise SpeechError("Verification report does not certify this plan")
    offset = 0
    try:
        for record, entry, request in zip(report["segments"], segments, requests, strict=True):
            if (record["status"] != VERIFIED or record["source"] != request.context["source"]
                    or any(record[key] != val for key, val in entry.items())
                    or record["expected_text"] != request.fields["input"] or record["start_frame"] != offset):
                raise ValueError
            index = record["selected_attempt"]
            if type(index) is not int or not 0 <= index <= MAX_RETRIES or len(record["candidates"]) != index + 1:
                raise ValueError
            for attempt, candidate in enumerate(record["candidates"]):
                if (candidate["attempt"] != attempt or candidate["tts_request_key"]
                        != _retry_request(request, entry["id"], attempt).key
                        or candidate["sample_rate"] != request.provider.sample_rate):
                    raise ValueError
                frames = candidate["frames"]
                if frames is not None and (type(frames) is not int or frames <= 0):
                    raise ValueError
                if frames is None and candidate["audio_sha256"] is not None:
                    raise ValueError
                if frames is not None and not SHA256.fullmatch(candidate["audio_sha256"]):
                    raise ValueError
                if manifest.get("synthesis_mode") == edge.MODE and not edge.validate_evidence(
                        _retry_request(request, entry["id"], attempt), candidate):
                    if attempt == index or candidate["status"] != "edge_candidate_rejected":
                        raise ValueError
                    continue
                if (frames is None or candidate["status"] != (VERIFIED if attempt == index else "lexical_mismatch")
                        or len(candidate["heard_text"]) > MAX_TRANSCRIPT):
                    raise ValueError
                language, locale = _comparison_options(manifest, request)
                evidence = compare_text(record["expected_text"], candidate["heard_text"], language, locale=locale)
                if (evidence != candidate["comparison"] or evidence["match"] != (attempt == index)):
                    raise ValueError
            if record["selected_audio_sha256"] != candidate["audio_sha256"]:
                raise ValueError
            offset += candidate["frames"]
            if record["end_frame"] != offset:
                raise ValueError
        artifact = report["output"]
        if (artifact["frames"] != offset or artifact["sample_rate"] != requests[0].provider.sample_rate
                or report["candidate_sha256"] != _hash(_selected(report["segments"]))
                or report["metrics"] != _metrics(report["segments"])
                or not stat.S_ISREG(output.lstat().st_mode)
                or artifact["sha256"] != digest_file(output)):
            raise ValueError
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OSError, SpeechError):
        raise SpeechError("Verification report, selected candidates or output digest did not validate") from None


def _check_mp3(output: Path, decoded: Path, frames: int, ffmpeg: str) -> None:
    convert_audio(ffmpeg, ["-f", "mp3", "-i", str(output), "-f", "s16le", "-c:a", "pcm_s16le", str(decoded)])
    if decoded.stat().st_size != 2 * frames:
        raise SpeechError("Verified MP3 decoded duration differs from selected speech")


def validate_report(plan: Plan | edge.EdgePlan, output: Path, path: Path, config: VerificationConfig) -> dict:
    """Validate a verified report and its output offline against the supplied plan."""
    report = _read_report(path)
    if report is None:
        raise SpeechError("Verification report is missing")
    with tempfile.TemporaryDirectory(prefix="md2audio-report-") as directory:
        work = Path(directory)
        ffmpeg = require_ffmpeg()
        requests, manifest, segments, file_binding = _prepare_job(plan, work, ffmpeg, config)
        if any(report.get(key) != value for key, value in file_binding.items()):
            raise SpeechError("Verification report does not bind these exact input file bytes")
        _validate(report, output, manifest, segments, requests)
        _check_mp3(output, work / "decoded.pcm", report["output"]["frames"], ffmpeg)
    keys = ("schema", "status", "plan_sha256", "text_sha256", "candidate_sha256", "output", *file_binding)
    if isinstance(plan, edge.EdgePlan):
        keys += ("synthesis_mode", "voice_map")
    return {key: report[key] for key in keys}


def _verify_segments(requests: list[SpeechRequest], report: dict, verifier: GroqVerifier,
                     cache: Path | None, offline: bool, retries: int, work: Path, ffmpeg: str) -> list[tuple]:
    is_edge = report.get("synthesis_mode") == edge.MODE
    reference_hashes = set() if is_edge else {request.context[key] for request in requests
                                             for key in ("original_reference_sha256", "wire_reference_sha256")}
    primary = {} if is_edge else _native(requests, work, cache, offline)
    ordered = []
    offset = 0
    for index, (request, item) in enumerate(zip(requests, report["segments"], strict=True)):
        item["status"] = "failed"  # Any exception before the verdict belongs to this segment.
        language, locale = _comparison_options(report, request)
        snapshot = work / f"selected-{index}.wav"
        best = None
        for attempt in range(retries + 1):
            retry = _retry_request(request, item["id"], attempt)
            candidate = {"attempt": attempt, "tts_request_key": retry.key, "sample_rate": request.provider.sample_rate}
            if is_edge:
                edge_cache = verifier.directory / "edge-candidates-v1" if cache is not None else None
                current, boundary = edge.candidate(retry, work, edge_cache, offline, ffmpeg)
                candidate["edge_boundary"] = boundary
                if not edge.admits_asr(boundary):
                    candidate.update(status="edge_candidate_rejected", frames=current.frames if current else None,
                                     audio_sha256=digest_file(current.path) if current else None)
                    item["candidates"].append(candidate)
                    continue
            else:
                current = (_native([retry], work, cache, offline) if attempt else primary).get(retry.key)
                if current is None:
                    raise VerificationDeferred("offline_resynthesis_cache_miss" if attempt else
                                               "offline_synthesis_cache_miss")
            if current.path.stat().st_size > verifier.config.max_upload_bytes:
                raise SpeechError("Candidate exceeds the Groq upload limit")
            shutil.copyfile(current.path, snapshot)
            audio = verify_wav(snapshot, request.provider.sample_rate)
            checksum = digest_file(snapshot)
            candidate.update(audio_sha256=checksum, frames=audio.frames, status="pending_asr")
            item["candidates"].append(candidate)
            if checksum in reference_hashes:
                raise SpeechError("Synthesized candidate matches an original reference")
            receipt = verifier.check(report["job_sha256"], {key: item[key] for key in ("id", "request_key", "text_sha256")},
                                     audio, checksum, language, use_cache=cache is not None, offline=offline)
            raw = receipt["response"]
            comparison = compare_text(item["expected_text"], raw["text"], language, locale=locale)
            candidate.update(status=VERIFIED if comparison["match"] else "lexical_mismatch", heard_text=raw["text"], comparison=comparison, model_revision=receipt["model_revision"],
                             asr_seconds=raw.get("duration"), asr_cached=receipt["cached"],
                             timestamps=[{key: segment[key] for key in ("start", "end", "text", "avg_logprob",
                                                                        "compression_ratio", "no_speech_prob")
                                          if key in segment} for segment in raw.get("segments", [])])
            rank = (not comparison["match"], comparison["cer"]["distance"], attempt)
            if best is None or rank < best:
                best = rank
                item.update(selected_attempt=attempt, selected_audio_sha256=checksum)
            if comparison["match"]:
                item.update(status=VERIFIED, start_frame=offset, end_frame=offset + audio.frames)
                ordered.append((item["expected_text"], audio, None))
                offset += audio.frames
                break
        else:
            item["status"] = "unresolved"
    return ordered


def render_verified_plan(plan: Plan | edge.EdgePlan, output: Path, report_path: Path, config: VerificationConfig,
                         *, use_cache: bool, offline: bool, retries: int) -> dict:
    """Verify, resume and publish without ever overwriting an existing destination."""
    if output.suffix.lower() != ".mp3":
        raise SpeechError("Verified output must have an .mp3 extension")
    if isinstance(plan, Plan) and config.api_key_env == plan.provider.bearer_token_env:
        raise SpeechError("Groq ASR and TTS credentials must use separate environment variables")
    if not 0 <= retries <= MAX_RETRIES or (offline and not use_cache):
        raise SpeechError("Invalid verification retry or cache options")
    native_cache = cache_directory()
    state = native_cache.with_name("verification-v1")
    output = output.parent.resolve() / output.name
    report_path = report_path.parent.resolve() / report_path.name
    if output == report_path or any(path.is_relative_to(native_cache.resolve()) or path.is_relative_to(state.resolve())
                                    for path in (output, report_path)):
        raise SpeechError("Output and report must be distinct and outside the speech caches")
    verifier = GroqVerifier(config, state)
    ffmpeg = require_ffmpeg()
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for path in sorted((output, report_path)):
            lock = stack.enter_context((state / f"{_hash(str(path))}.lock").open("ab"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SpeechError("Verification output or report is already in use") from None
        work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".verification-", dir=output.parent)))
        requests, manifest, identities, file_binding = _prepare_job(plan, work, ffmpeg, config)
        previous = _read_report(report_path)
        existing = os.path.lexists(output)
        if existing and not stat.S_ISREG(output.lstat().st_mode):
            raise SpeechError("Verified output destination must be a regular file")
        if previous is not None:
            if (previous.get("job_sha256") != manifest["job_sha256"]
                    or previous.get("destination") != str(output)):
                raise SpeechError("Existing report belongs to a different plan, policy or destination")
            if previous.get("status") == VERIFIED:
                if not use_cache:
                    raise SpeechError("An established verified result cannot be replaced with --no-cache")
                _validate(previous, output, manifest, identities, requests)
                if any(previous.get(key) != value for key, value in file_binding.items()):
                    previous.update(file_binding)
                    _write_report(report_path, previous, replace_previous=True)
                return previous
        if existing and not offline:
            raise SpeechError("Existing output requires its validated report or offline recovery")

        report = {"schema": REPORT_SCHEMA, **manifest, **file_binding,
                  "destination": str(output), "mode": "strict",
                  "max_verification_retries": retries,
                  "segments": [{**identity, "expected_text": request.fields["input"],
                                "status": "pending", "source": request.context["source"], "candidates": []}
                               for identity, request in zip(identities, requests, strict=True)],
                  "output": None, "candidate_sha256": None, "reason": None, "resume_after_unix": None}
        try:
            ordered = _verify_segments(requests, report, verifier, native_cache if use_cache else None,
                                       offline, retries, work, ffmpeg)
            if len(ordered) != len(identities):
                rejected = any(item["status"] == "unresolved" and item.get("selected_attempt") is None
                               for item in report["segments"])
                report.update(status="unresolved", reason="edge_candidate_rejected" if rejected else "lexical_mismatch")
            else:
                pending = work / "verified.mp3"
                comment = "Edge preset speech" if isinstance(plan, edge.EdgePlan) else "Reference-conditioned translated speech"
                assemble_audio(ordered, pending, work, ffmpeg, comment=comment)
                rate = requests[0].provider.sample_rate
                frames = sum(audio.frames for _, audio, _ in ordered)
                _check_mp3(pending, work / "combined.pcm", frames, ffmpeg)
                checksum = digest_file(pending)
                if existing:
                    if digest_file(output) != checksum:
                        raise SpeechError("Existing output differs from the independently rebuilt verified bytes")
                else:
                    os.link(pending, output)
                    _sync_dir(output.parent)
                report.update(status=VERIFIED, output={"sha256": checksum, "frames": frames, "sample_rate": rate},
                              candidate_sha256=_hash(_selected(report["segments"])))
        except VerificationDeferred as exc:
            report.update(status="deferred", reason=str(exc), resume_after_unix=exc.resume_at)
            for item in report["segments"]:
                if item["status"] == "failed":
                    item["status"] = "deferred"
        except (SpeechError, OSError) as exc:
            report.update(status="failed", reason=str(exc) if isinstance(exc, SpeechError) else "local_io_failure")
        report["coverage"] = {status: sum(item["status"] == status for item in report["segments"])
                              for status in (VERIFIED, "unresolved", "failed", "deferred", "pending")}
        report["metrics"] = _metrics(report["segments"])
        report["budget"] = {**verifier.usage(report["job_sha256"]), "limits": config.limits,
                            "max_upload_bytes": config.max_upload_bytes}
        _write_report(report_path, report, replace_previous=previous is not None)
        return report
