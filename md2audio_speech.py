"""External speech transport, verified per-request cache and ordered audio assembly."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
import random
import re
import shutil
import stat
import subprocess
import tempfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

SHA256 = re.compile(r"[0-9a-f]{64}")
MAX_WAV_BYTES = 64 * 1024 * 1024
MP3_RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000)
RETRY_ATTEMPTS = 3
QWEN_MAX_INPUT_CHARS = 500
QWEN_MAX_BODY_BYTES = 4 * 1024 * 1024


class SpeechError(RuntimeError):
    """An external synthesis failure with a diagnostic safe to display."""


@dataclass(frozen=True)
class Provider:
    name: str
    url: str
    model: str
    model_revision: str
    bearer_token_env: str | None
    profile: str
    sample_rate: int
    timeout_seconds: float
    connect_timeout_seconds: float
    max_input_chars: int
    authorization_scope: str | None


def load_providers(path: Path) -> dict[str, Provider]:
    try:
        with path.open("rb") as file:
            document = tomllib.load(file)
    except (OSError, ValueError):
        raise SpeechError("Cannot read provider config as TOML") from None
    entries = document.get("providers")
    if (set(document) - {"schema_version", "providers"} or
            type(document.get("schema_version", 2)) is not int or
            document.get("schema_version", 2) != 2 or
            not isinstance(entries, dict) or not entries):
        raise SpeechError("Provider config requires nonempty [providers.NAME] tables (schema_version = 2)")
    providers = {}
    for name, entry in entries.items():
        fields = {
            "type", "base_url", "model", "model_revision", "bearer_token_env", "profile",
            "sample_rate", "timeout_seconds", "connect_timeout_seconds", "max_input_chars",
            "response_format", "authorization_scope",
        }
        if (not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) or name == "edge" or
                not isinstance(entry, dict) or set(entry) - fields or
                entry.get("type", "openai-speech") != "openai-speech" or
                entry.get("response_format", "wav") != "wav"):
            raise SpeechError("Invalid provider table or unsupported adapter option")
        for field in ("base_url", "model", "model_revision"):
            value = entry.get(field)
            if (not isinstance(value, str) or not value or value != value.strip() or
                    len(value) > 512 or any(not char.isprintable() for char in value)):
                raise SpeechError(f"Provider {name} requires a valid {field}")
        profile = entry.get("profile", "qwen3-tts-base" if name == "local_hq" else "preset")
        token_env = entry.get("bearer_token_env")
        if (profile not in ("preset", "qwen3-tts-base") or
                (token_env is not None and (not isinstance(token_env, str) or
                 not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token_env))) or
                (profile == "qwen3-tts-base" and token_env is None)):
            raise SpeechError(f"Provider {name} has an unsupported profile or invalid bearer_token_env")
        scope = entry.get("authorization_scope")
        if scope is not None and (
            profile != "qwen3-tts-base" or not isinstance(scope, str) or
            not scope or len(scope) > 256 or scope != scope.strip() or not scope.isprintable()
        ):
            raise SpeechError(f"Provider {name} has an invalid reference authorization_scope")
        raw_url = entry["base_url"]
        try:
            url = urlsplit(raw_url)
            port = url.port
            if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
                    or (port is not None and port <= 0) or url.path.rstrip("/") not in ("", "/v1")
                    or url.query or url.fragment or any(char.isspace() or char in "\\?#%" for char in raw_url)):
                raise ValueError
        except ValueError:
            raise SpeechError(f"Provider {name} needs an HTTP(S) base_url with an optional /v1 path") from None
        rate = entry.get("sample_rate", 24000)
        max_chars = QWEN_MAX_INPUT_CHARS if profile == "qwen3-tts-base" else 100_000
        limit = entry.get("max_input_chars", min(4000, max_chars))
        timeout = entry.get("timeout_seconds", 86400)
        connect = entry.get("connect_timeout_seconds", 10)
        if (type(rate) is not int or rate not in MP3_RATES or
                (profile == "qwen3-tts-base" and rate != 24000) or
                type(limit) is not int or not 1 <= limit <= max_chars or
                any(type(value) not in (int, float) or not 0 < value <= 86400 for value in (timeout, connect))):
            raise SpeechError(f"Provider {name} has invalid audio, input or deadline limits")
        providers[name] = Provider(
            name, f"{url.scheme}://{url.netloc.lower()}/v1/audio/speech",
            entry["model"], entry["model_revision"], token_env, profile, rate, timeout, connect, limit, scope,
        )
    return providers


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True)
class SpeechRequest:
    provider: Provider
    fields: dict
    context: dict | None = None
    reference_wav: Path | None = None
    cache_variant: str | None = None

    @property
    def identity(self) -> dict:
        return {
            "schema": "md2audio.external-speech.v1",
            "provider": self.provider.name,
            "endpoint": self.provider.url,
            "profile": self.provider.profile,
            "model_revision": self.provider.model_revision,
            "sample_rate": self.provider.sample_rate,
            "request_sha256": digest_bytes(canonical_json(self.fields)),
            "reference": self.context,
            **({"cache_variant": self.cache_variant} if self.cache_variant is not None else {}),
        }

    @property
    def key(self) -> str:
        return digest_bytes(canonical_json(self.identity))

    def payload(self) -> tuple[bytes | aiohttp.Payload, int]:
        fields = canonical_json(self.fields)
        if self.reference_wav is None:
            return fields, len(fields)
        prefix = fields[:-1] + b',"ref_audio":"data:audio/wav;base64,'
        suffix = b'"}'
        wav = self.reference_wav
        size = len(prefix) + 4 * ((wav.stat().st_size + 2) // 3) + len(suffix)

        async def chunks():
            yield prefix
            with wav.open("rb") as source:
                while chunk := source.read(49152):  # divisible by three for base64
                    yield base64.b64encode(chunk)
            yield suffix

        if size > QWEN_MAX_BODY_BYTES:
            raise SpeechError("Base speech request exceeds the encoded request size limit")
        return aiohttp.payload.AsyncIterablePayload(chunks(), content_type="application/json"), size


def checked_text(text: str, limit: int, label: str, *, qwen: bool = False) -> None:
    if (not isinstance(text, str) or not text.strip() or len(text) > limit or "\0" in text or
            any("\ud800" <= char <= "\udfff" for char in text)):
        raise SpeechError(f"{label} must be nonempty Unicode text within {limit} characters")
    if qwen and any(ord(char) < 32 and char not in "\t\r\n" for char in text):
        raise SpeechError(f"{label} contains an unsupported control character")


def preset_request(provider: Provider, text: str, voice: str, speed: float) -> SpeechRequest:
    if provider.profile != "preset":
        raise SpeechError(f"Provider {provider.name} requires a reference-conditioned descriptor")
    checked_text(text, provider.max_input_chars, "Speech input")
    checked_text(voice, 256, "Speech voice")
    if speed != 1:
        raise SpeechError("This external preset adapter supports only the default speed")
    return SpeechRequest(provider, {
        "model": provider.model, "input": text, "voice": voice, "response_format": "wav",
    })


def cache_directory() -> Path:
    root = Path(os.environ.get("XDG_CACHE_HOME", ""))
    return (root if root.is_absolute() else Path.home() / ".cache") / "md2audio" / "external-speech-v1"


@dataclass(frozen=True)
class Audio:
    path: Path
    frames: int
    rate: int


def verify_wav(path: Path, sample_rate: int) -> Audio:
    try:
        with wave.open(str(path), "rb") as stream:
            frames = stream.getnframes()
            if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, sample_rate):
                raise SpeechError(f"Expected {sample_rate} Hz mono signed 16-bit PCM WAV")
            if not frames:
                raise SpeechError("Provider returned empty WAV")
            count = 0
            while data := stream.readframes(32768):
                count += len(data)
            if count != frames * 2 or stream.readframes(1):
                raise SpeechError("Provider returned truncated WAV")
    except (wave.Error, EOFError, OSError):
        raise SpeechError("Provider returned invalid PCM WAV") from None
    return Audio(path, frames, sample_rate)


def cached_audio(request: SpeechRequest, cache: Path | None) -> Audio | None:
    if cache is None:
        return None
    try:
        with (cache / f"{request.key}.json").open("rb") as receipt:
            data = json.loads(receipt.read(16384))
        if not isinstance(data, dict) or data.get("identity") != request.identity:
            return None
        digest = data.get("audio_sha256")
        if not isinstance(digest, str) or not SHA256.fullmatch(digest):
            return None
        wav = cache / f"{digest}.wav"
        if wav.stat().st_size > MAX_WAV_BYTES or digest_file(wav) != digest:
            return None
        return verify_wav(wav, request.provider.sample_rate)
    except (OSError, ValueError, SpeechError):
        return None


def store_audio(request: SpeechRequest, audio: Audio, cache: Path, checksum: str) -> Audio:
    wav = cache / f"{checksum}.wav"
    audio.path.replace(wav)
    # Publish the receipt only after the verified audio is in place.
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as receipt:
        pending = Path(receipt.name)
        try:
            receipt.write(canonical_json({"identity": request.identity, "audio_sha256": checksum}))
            receipt.flush()
            os.fsync(receipt.fileno())
            pending.replace(cache / f"{request.key}.json")
        finally:
            pending.unlink(missing_ok=True)
    descriptor = os.open(cache, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return Audio(wav, audio.frames, audio.rate)


class _ResponseSpool:
    def __init__(self, directory: Path):
        self.directory = directory
        self.output = None
        self.digest = hashlib.sha256()

    def write(self, block: bytes) -> None:
        if self.output is None:
            self.output = tempfile.NamedTemporaryFile(
                mode="wb", prefix=".speech-", suffix=".wav", dir=self.directory, delete=False,
            )
        self.output.write(block)
        self.digest.update(block)

    def finish(self, request: SpeechRequest, cache: Path | None) -> Audio:
        if self.output is None:
            raise SpeechError("Provider returned empty WAV")
        self.output.flush()
        os.fsync(self.output.fileno())
        self.output.close()
        audio = verify_wav(Path(self.output.name), request.provider.sample_rate)
        return store_audio(request, audio, cache, self.digest.hexdigest()) if cache is not None else audio

    def discard(self) -> None:
        if self.output is not None:
            try:
                self.output.close()
            finally:
                Path(self.output.name).unlink(missing_ok=True)


async def _on_disk(operation, *args, executor: ThreadPoolExecutor | None = None):
    pending = executor.submit(operation, *args) if executor is not None else None
    job = (asyncio.wrap_future(pending) if pending is not None else
           asyncio.get_running_loop().run_in_executor(None, operation, *args))
    try:
        return await asyncio.shield(job)
    except asyncio.CancelledError:
        if pending is not None and pending.cancel():
            raise
        # Once a worker owns the file, join before closing or unlinking it.
        while not job.done():
            try:
                await asyncio.shield(job)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not job.cancelled():
            job.exception()
        raise


def _retry_delay(value: str | None, attempt: int) -> float:
    if value:
        if re.fullmatch(r"[0-9]{1,12}", value):
            return float(value)
        if re.fullmatch(r"[0-9]+", value):
            return math.inf
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            return max(0, date.timestamp() - time.time())
        except (ValueError, TypeError, OverflowError, OSError):
            pass
    return float(2 ** attempt)


async def _fetch(session: aiohttp.ClientSession, request: SpeechRequest, token: str | None,
                 spool: _ResponseSpool) -> None:
    provider = request.provider
    deadline = time.monotonic() + provider.timeout_seconds
    headers = {"Content-Type": "application/json", "Accept": "audio/wav", "Accept-Encoding": "identity"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    for attempt in range(RETRY_ATTEMPTS):
        if time.monotonic() >= deadline:
            raise SpeechError(f"Provider {provider.name} exceeded the queue and synthesis deadline")
        body, size = request.payload()
        headers["Content-Length"] = str(size)
        try:
            async with session.post(
                provider.url, data=body, headers=headers, allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=deadline - time.monotonic(),
                                              connect=provider.connect_timeout_seconds),
            ) as response:
                if response.status in (429, 503):
                    delay = _retry_delay(response.headers.get("Retry-After"), attempt) + random.uniform(0, 0.25)
                    if attempt + 1 == RETRY_ATTEMPTS or time.monotonic() + delay >= deadline:
                        raise SpeechError(f"Provider {provider.name} is overloaded (HTTP {response.status})")
                elif response.status != 200:
                    raise SpeechError(f"Provider {provider.name} rejected speech (HTTP {response.status})")
                else:
                    revisions = response.headers.getall("X-Model-Revision", ())
                    if provider.profile == "qwen3-tts-base" and any(
                        value != provider.model_revision for value in revisions
                    ):
                        raise SpeechError(f"Provider {provider.name} returned an unexpected model revision")
                    if any(value.strip().casefold() == "true"
                           for value in response.headers.getall("x-audio-truncated", ())):
                        raise SpeechError(f"Provider {provider.name} reported truncated audio")
                    if response.content_type != "audio/wav" or (
                            response.content_length is not None and response.content_length > MAX_WAV_BYTES):
                        raise SpeechError(f"Provider {provider.name} did not return a bounded audio/wav response")
                    total = 0
                    async for block in response.content.iter_chunked(65536):
                        total += len(block)
                        if total > MAX_WAV_BYTES:
                            raise SpeechError("Provider audio exceeds the response size limit")
                        await _on_disk(spool.write, block)
                    return
        except (asyncio.TimeoutError, aiohttp.ClientError, UnicodeError, ValueError):
            raise SpeechError(
                f"Provider {provider.name} transport outcome unknown; rerun to resume cached work"
            ) from None
        await asyncio.sleep(delay)
    raise AssertionError("unreachable speech retry state")


async def synthesize_requests(requests: dict[str, SpeechRequest], work: Path,
                              cache: Path | None) -> dict[str, Audio]:
    ready = {}
    missing = []
    tokens = {}
    if cache is not None:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = cache.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise SpeechError("External speech cache must be a private directory owned by the current user")
    for key, request in requests.items():
        audio = cached_audio(request, cache)
        if audio is not None:
            ready[key] = audio
            continue
        env = request.provider.bearer_token_env
        if env is not None and env not in tokens:
            token = os.environ.get(env, "")
            if not re.fullmatch(r"[!-~]+", token):
                raise SpeechError(f"Missing or invalid bearer credential in environment variable {env}")
            tokens[env] = token
        missing.append((key, request, tokens.get(env)))
    if not missing:
        return ready

    connector = aiohttp.TCPConnector(limit=0, limit_per_host=0)
    # Keep fsync and verification separate from streaming writes and network I/O.
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="speech-publish") as publisher:
        async with aiohttp.ClientSession(connector=connector, trust_env=False, auto_decompress=False,
                                         cookie_jar=aiohttp.DummyCookieJar()) as session:
            async def fetch_one(request, token):
                spool = _ResponseSpool(cache if cache is not None else work)
                try:
                    await _fetch(session, request, token, spool)
                    return await _on_disk(spool.finish, request, cache, executor=publisher)
                except BaseException:
                    if spool.output is not None:
                        await _on_disk(spool.discard)
                    raise

            results = await asyncio.gather(
                *(fetch_one(request, token) for _, request, token in missing),
                return_exceptions=True,
            )
    failures = [(key, result) for (key, _, _), result in zip(missing, results)
                if isinstance(result, BaseException)]
    if failures:
        key, failure = failures[0]
        message = str(failure) if isinstance(failure, SpeechError) else type(failure).__name__
        raise SpeechError(f"{len(failures)} speech request(s) failed; first {key[:12]}: {message}")
    ready.update((key, audio) for (key, _, _), audio in zip(missing, results))
    return ready


def require_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SpeechError("FFmpeg is required for external speech")
    return ffmpeg


def convert_audio(ffmpeg: str, args: list[str]) -> None:
    try:
        subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror", "-y", *args],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       check=True)
    except (OSError, subprocess.CalledProcessError):
        raise SpeechError("FFmpeg could not convert verified speech audio") from None


def assemble_audio(items: list[tuple[str, Audio, list[dict] | None]], output: Path, work: Path,
                   ffmpeg: str, *, comment: str | None = None) -> list[dict]:
    """Stream normalized PCM in input order and publish one final MP3."""
    rate = max(audio.rate for _, audio, _ in items)
    combined = work / "combined.pcm"
    boundaries = []
    offset = 0
    with combined.open("wb") as target:
        for text, audio, exact in items:
            if audio.rate != rate:
                normalized = work / "normalized.wav"
                convert_audio(ffmpeg, ["-i", str(audio.path), "-ar", str(rate), "-c:a", "pcm_s16le", str(normalized)])
                audio = verify_wav(normalized, rate)
            with wave.open(str(audio.path), "rb") as source:
                while chunk := source.readframes(32768):
                    target.write(chunk)
            start = offset * 10_000_000 // rate
            offset += audio.frames
            end = offset * 10_000_000 // rate
            if exact is None:
                boundaries.append({"text": text, "offset": start, "duration": end - start})
            else:
                boundaries.extend({**item, "offset": start + int(item["offset"])} for item in exact)
    descriptor, filename = tempfile.mkstemp(prefix=".speech-", suffix=".mp3", dir=output.parent)
    os.close(descriptor)
    pending = Path(filename)
    try:
        convert_audio(ffmpeg, ["-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", str(combined),
                               "-c:a", "libmp3lame", "-q:a", "2",
                               *(["-metadata", f"comment={comment}"] if comment else []),
                               str(pending)])
        with pending.open("rb") as result:
            if not result.read(1):
                raise SpeechError("Encoder produced empty audio")
            os.fsync(result.fileno())
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    return boundaries


def render_dialogue(turns, edge_voices, output, *, use_cache, render_edge, prepare) -> list[dict]:
    ffmpeg = require_ffmpeg()
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = cache_directory() if use_cache else None
    with tempfile.TemporaryDirectory(prefix=".speech-", dir=output.parent) as directory:
        work = Path(directory)
        ordered = prepare(work, ffmpeg)
        requests = {request.key: request for request in ordered if request is not None}
        order = [request.key if request is not None else None for request in ordered]

        def edge_audio():
            result = {}
            for index, (turn, key) in enumerate(zip(turns, order)):
                if key is not None:
                    continue
                mp3 = work / f"edge-{index}.mp3"
                wav = mp3.with_suffix(".wav")
                exact = render_edge(turn, edge_voices[turn.speaker], mp3)
                convert_audio(ffmpeg, ["-i", str(mp3), "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(wav)])
                result[index] = (verify_wav(wav, 24000), exact)
            return result

        async def both():
            return await asyncio.gather(synthesize_requests(requests, work, cache),
                                        asyncio.to_thread(edge_audio), return_exceptions=True)

        external, edge = asyncio.run(both())
        for result in (external, edge):
            if isinstance(result, BaseException):
                raise result
        items = [(turn.text, *(edge[index] if key is None else (external[key], None)))
                 for index, (turn, key) in enumerate(zip(turns, order))]
        return assemble_audio(items, output, work, ffmpeg)
