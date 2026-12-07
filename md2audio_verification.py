"""Opt-in speech verification and a durable, installation-wide Groq quota ledger."""

from __future__ import annotations

import asyncio
import fcntl
import json
import math
import os
import re
import sqlite3
import stat
import time
import unicodedata
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import timezone
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Iterator, Protocol

import aiohttp

from md2audio_speech import Audio, SpeechError, canonical_json, digest_bytes, tomllib

__all__ = [
    "GroqVerifier", "VerificationConfig", "VerificationDeferred", "compare_text",
    "load_verification_config",
]

MODEL = "whisper-large-v3"
ENDPOINT = "https://api.groq.com/openai/v1/audio/transcriptions"
POLICY = "md2audio.lexical.v1"
EDGE_POLICY = "md2audio.lexical.edge.v1"
REPORT_SCHEMA = "md2audio.verification-report.v1"
MAX_UPLOAD = 25_000_000
MAX_RESPONSE = 1_000_000
MAX_TRANSCRIPT = 4000
MIN_BILLED_SECONDS = 10
LIMITS = (
    ("requests_per_minute", 60, 20, 1),
    ("requests_per_day", 86400, 2000, 1),
    ("audio_seconds_per_hour", 3600, 7200, 0),
    ("audio_seconds_per_day", 86400, 28800, 0),
)
OPTIONS = {"model": MODEL, "response_format": "verbose_json", "temperature": "0",
           "timestamp_granularities[]": "segment"}
_HAN = r"[\u3400-\u9fff\U00020000-\U000323af]"
_WIDTH = str.maketrans({chr(i): chr(i - 0xFEE0) for i in range(0xFF01, 0xFF5F)}
                       | {"’": "'", "‘": "'"})
# Exclude collapsed distinctions such as 發/髮, 後/后, and 臺/檯/颱.
_MANDARIN_VARIANTS = str.maketrans(
    "碼頭語說劑體應該時間嗎這個藥點負無開關讀聽寫現實數據組織經濟檢測聲驗證",
    "码头语说剂体应该时间吗这个药点负无开关读听写现实数据组织经济检测声验证",
)
_DIGITS = "零一二三四五六七八九"
_MEASURE = re.compile(
    rf"(?<![A-Za-z0-9{_DIGITS}〇兩两十百千萬万億亿点正负.，,+−%/:%-])"
    rf"(?P<number>[1-9]?[0-9]"
    rf"(?:\.[0-9]{{1,3}})?|(?:[一二三四五六七八九]?十[一二三四五六七八九]?|[{_DIGITS}])"
    rf"(?:点[{_DIGITS}]{{1,3}})?)"
    r" *(?P<unit>毫克|公克|公斤|毫升|公升|公里|公分)(?![A-Za-z0-9])"
)
_CRITICAL = {
    "number_or_unit": re.compile(r"[+\-−]?(?:[0-9]+(?:[.,][0-9]+)*|[零〇一二兩两三四五六七八九十百千萬万億亿点]+)"
                                 r"(?: *(?:毫克|公克|公斤|毫升|公升|公里|公分|[a-zA-Zµμ%°]+))?"),
    "negation_or_modality": re.compile(r"不|無|无|沒|没|未|勿|禁止|必須|必须|應|应|可以"
                                       r"|\b(?:no|not|never|must|may|should|cannot|without)\b|n't\b",
                                       re.IGNORECASE),
}


class VerificationDeferred(SpeechError):
    """Verification can resume after the specified Unix timestamp, if known."""

    def __init__(self, reason: str, resume_at: float | None = None):
        super().__init__(reason)
        self.resume_at = resume_at


@dataclass(frozen=True)
class VerificationConfig:
    authorization_namespace: str
    api_key_env: str
    limits: dict[str, int]
    max_upload_bytes: int


def load_verification_config(path: Path) -> VerificationConfig:
    """Require an explicit free-account attestation and conservative local caps."""
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except (OSError, ValueError):
        raise SpeechError("Cannot read verification config as TOML") from None
    known = {item[0] for item in LIMITS}
    if (set(data) - known - {"schema_version", "free_account_confirmed", "authorization_namespace",
                             "api_key_env", "max_upload_bytes"}
            or type(data.get("schema_version")) is not int or data["schema_version"] != 1
            or data.get("free_account_confirmed") is not True):
        raise SpeechError("Verification config requires schema_version = 1 and free_account_confirmed = true")
    namespace = data.get("authorization_namespace")
    env = data.get("api_key_env", "GROQ_API_KEY")
    upload = data.get("max_upload_bytes", MAX_UPLOAD)
    if not isinstance(namespace, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", namespace):
        raise SpeechError("Verification requires a non-secret authorization_namespace")
    if not isinstance(env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", env):
        raise SpeechError("Verification api_key_env must name an environment variable")
    if type(upload) is not int or not 1 <= upload <= MAX_UPLOAD:
        raise SpeechError("Verification max_upload_bytes must be within the free-tier upload ceiling")
    for name, _, maximum, is_request in LIMITS:
        value = data.get(name)
        if type(value) is not int or not (1 if is_request else MIN_BILLED_SECONDS) <= value <= maximum:
            raise SpeechError(f"Verification requires {name} within the documented free-tier ceiling")
    return VerificationConfig(namespace, env, {name: data[name] for name in known}, upload)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_WIDTH)
    # Preserve punctuation within identifiers and numbers, as well as signs, slashes and units.
    text = re.sub(r"(?<!\w)\.(?![0-9])|\.(?!\w)|(?<![0-9]),|,(?![0-9])|[。、「」『』]|(?<![0-9])!(?!=)", " ", text)
    text = re.sub(r"(?<!\w)[A-Z][a-z]{2,}(?!\w)", lambda match: match[0].lower(), text)
    text = " ".join(text.split())
    return re.sub(rf"(?<={_HAN}) +| +(?={_HAN})", "", text)


def _edits(expected, heard) -> dict:
    """Levenshtein edit distance and deterministic, coalesced edit spans."""
    cols = len(heard) + 1
    steps = [bytearray(cols) for _ in range(len(expected) + 1)]
    previous = list(range(cols))
    for i, left in enumerate(expected, 1):
        current = [i]
        for j, right in enumerate(heard, 1):
            diagonal = previous[j - 1] + (left != right)
            delete, insert = previous[j] + 1, current[j - 1] + 1
            distance = min(diagonal, delete, insert)
            current.append(distance)
            steps[i][j] = (left != right) if distance == diagonal else 2 if distance == delete else 3
        previous = current
    spans = []
    i, j = len(expected), len(heard)
    counts = {"substitute": 0, "delete": 0, "insert": 0}
    while i or j:
        step = steps[i][j] if i and j else (2 if i else 3)
        a, b = i - (step != 3), j - (step != 2)
        if step:
            op = ("equal", "substitute", "delete", "insert")[step]
            counts[op] += 1
            if spans and spans[-1]["op"] == op and spans[-1]["expected"][0] == i and spans[-1]["heard"][0] == j:
                spans[-1]["expected"][0], spans[-1]["heard"][0] = a, b
            else:
                spans.append({"op": op, "expected": [a, i], "heard": [b, j]})
        i, j = a, b
    return {"distance": previous[-1], "reference_count": len(expected),
            "counts": counts, "spans": spans[::-1]}


def _mandarin_measure(match: re.Match) -> str:
    number = match["number"]
    if number.isascii():
        return number + match["unit"]
    integer, dot, fraction = number.partition("点")
    if "十" in integer:
        tens, ones = integer.split("十")
        value = 10 * (_DIGITS.index(tens) if tens else 1) + (_DIGITS.index(ones) if ones else 0)
    else:
        value = _DIGITS.index(integer)
    return str(value) + ("." + "".join(str(_DIGITS.index(char)) for char in fraction) if dot else "") + match["unit"]


def compare_text(expected: str, heard: str, language: str, *, locale: str | None = None) -> dict:
    """Compare exact input and independent ASR text under the versioned lexical policy."""
    normalized, recognized = _normalize(expected), _normalize(heard)
    base_match = normalized == recognized
    if locale in ("zh-CN", "zh-TW"):
        lexical = normalized.translate(_MANDARIN_VARIANTS), recognized.translate(_MANDARIN_VARIANTS)
        normalized, recognized = (_MEASURE.sub(_mandarin_measure, text) for text in lexical)
    # Most podcast chunks agree. Avoid quadratic alignment for equal evidence.
    def metric(left, right):
        if left != right:
            return _edits(left, right)
        return {"distance": 0, "reference_count": len(left),
                "counts": {"substitute": 0, "delete": 0, "insert": 0}, "spans": []}

    chars = metric(normalized, recognized)
    words = metric(normalized.split(), recognized.split()) if language == "en" else None
    raw_spans = [{"op": op, "expected": [a, b], "heard": [c, d]}
                 for op, a, b, c, d in SequenceMatcher(None, expected, heard, autojunk=False).get_opcodes()
                 if op != "equal"]
    result = {"match": bool(normalized) and normalized == recognized, "raw_spans": raw_spans,
              "expected_normalized": normalized, "heard_normalized": recognized, "cer": chars, "wer": words}
    if locale is not None:
        result["match_kind"] = ("normalized_exact" if base_match else "mandarin_equivalence") if result["match"] else None
        result["critical_differences"] = [name for name, pattern in _CRITICAL.items()
                                          if pattern.findall(normalized) != pattern.findall(recognized)]
    return result


def _validate_response(data: object, seconds: float) -> dict:
    if (not isinstance(data, dict) or not isinstance(data.get("text"), str)
            or len(data["text"]) > MAX_TRANSCRIPT
            or data.get("model", MODEL) != MODEL):
        raise SpeechError("Groq returned an invalid transcription")
    duration = data.get("duration")
    if duration is not None and (type(duration) not in (float, int) or not 0 < duration <= seconds + 1):
        raise SpeechError("Groq reported an unexpected audio duration")
    # Groq occasionally rounds timestamp endpoints. These are diagnostics, never a pass gate.
    segments = data.get("segments", [])
    if not isinstance(segments, list) or len(segments) > MAX_TRANSCRIPT:
        raise SpeechError("Groq returned invalid timestamp diagnostics")
    for segment in segments:
        if not isinstance(segment, dict):
            raise SpeechError("Groq returned invalid timestamp diagnostics")
        start, end = segment.get("start"), segment.get("end")
        if (type(start) not in (float, int) or type(end) not in (float, int)
                or not 0 <= start <= end <= seconds + 1):
            raise SpeechError("Groq returned invalid timestamp diagnostics")
    try:
        json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, RecursionError):
        raise SpeechError("Groq returned invalid transcription data") from None
    return data


class _Transcribe(Protocol):
    def __call__(self, audio: bytes, language: str, token: str) -> tuple[int, dict, object]: ...


async def _post(audio: bytes, language: str, token: str) -> tuple[int, dict, object]:
    form = aiohttp.FormData()
    for name, value in {**OPTIONS, "language": language}.items():
        form.add_field(name, value)
    form.add_field("file", audio, filename="candidate.wav", content_type="audio/wav")
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    async with aiohttp.ClientSession(trust_env=False, cookie_jar=aiohttp.DummyCookieJar(),
                                     timeout=aiohttp.ClientTimeout(total=45, connect=10)) as session:
        async with session.post(ENDPOINT, headers=headers, data=form, allow_redirects=False) as response:
            quota = {key.lower(): value for key, value in response.headers.items()
                     if key.lower() in {"retry-after", "x-ratelimit-remaining-requests",
                                        "x-ratelimit-reset-requests", "x-model-revision"}}
            if response.status != 200:
                return response.status, quota, None
            data = bytearray()
            async for block in response.content.iter_chunked(65536):
                data.extend(block)
                if len(data) > MAX_RESPONSE:
                    return response.status, quota, None
            try:
                return response.status, quota, json.loads(data)
            except (ValueError, RecursionError):
                return response.status, quota, None


def _transcribe(audio: bytes, language: str, token: str) -> tuple[int, dict, object]:
    return asyncio.run(_post(audio, language, token))


def _reset_delay(headers: dict, now: float) -> float:
    retry = headers.get("retry-after", "")
    delays = []
    if re.fullmatch(r"[0-9]{1,10}", retry):
        delays.append(float(retry))
    elif retry:
        try:
            date = parsedate_to_datetime(retry)
            delays.append(date.replace(tzinfo=date.tzinfo or timezone.utc).timestamp() - now)
        except (ValueError, TypeError, OverflowError, OSError):
            pass
    reset = headers.get("x-ratelimit-reset-requests", "")
    parts = re.findall(r"([0-9]{1,10}(?:\.[0-9]{1,6})?)(ms|d|h|m|s)", reset)
    if parts and "".join(value + unit for value, unit in parts) == reset:
        factors = {"d": 86400, "h": 3600, "m": 60, "s": 1, "ms": .001}
        delays.append(sum(float(value) * factors[unit] for value, unit in parts))
    return max(1, *delays) if delays else 86400


class GroqVerifier:
    """Cache independent ASR responses and reserve quota before every upload."""

    def __init__(self, config: VerificationConfig, directory: Path,
                 *, transcribe: _Transcribe | None = None):
        self.config = config
        self.directory = directory
        self.transcribe = transcribe or _transcribe
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise SpeechError("Verification state must be a private directory owned by the current user")

    @contextmanager
    def _ledger(self) -> Iterator[sqlite3.Connection]:
        path = self.directory / "quota.sqlite3"
        try:
            with closing(sqlite3.connect(path, timeout=5)) as db:
                with db:
                    db.execute("""CREATE TABLE IF NOT EXISTS attempts (
                        id INTEGER PRIMARY KEY, job TEXT, cache_key TEXT, sent REAL, audio REAL,
                        reserved INTEGER, outcome TEXT, resume REAL, response TEXT,
                        reported_audio REAL
                    )""")
                    db.execute("CREATE INDEX IF NOT EXISTS attempt_cache ON attempts (cache_key, outcome)")
                    db.execute("CREATE INDEX IF NOT EXISTS attempt_sent ON attempts (sent)")
                    db.execute("CREATE INDEX IF NOT EXISTS attempt_job ON attempts (job)")
                yield db
        except sqlite3.Error:
            raise SpeechError("Cannot safely access the verification quota ledger") from None

    def _admit(self, db: sqlite3.Connection, now: float, reserved: int) -> None:
        active = db.execute("SELECT MAX(resume) FROM attempts WHERE resume > ?", (now,)).fetchone()[0]
        if active is not None:
            raise VerificationDeferred("provider_cooldown_or_unknown_upload", active)
        recent = db.execute("SELECT sent, reserved FROM attempts WHERE sent > ? ORDER BY sent",
                            (now - 86400,)).fetchall()
        if recent and recent[-1][0] > now:
            raise VerificationDeferred("clock_rollback", recent[-1][0])
        resumes = []
        for name, window, _, is_request in LIMITS:
            limit = self.config.limits[name]
            cost = 1 if is_request else reserved
            if cost > limit:
                raise SpeechError(f"Candidate exceeds configured {name}")
            rows = [(sent, 1 if is_request else amount) for sent, amount in recent if sent > now - window]
            excess = sum(amount for _, amount in rows) + cost - limit
            if excess > 0:
                for sent, amount in rows:
                    excess -= amount
                    if excess <= 0:
                        resumes.append((sent + window, name))
                        break
        if resumes:
            resume, name = max(resumes)
            raise VerificationDeferred(f"local_{name}", resume)

    def check(self, job: str, segment: dict, audio: Audio, audio_sha256: str, language: str,
              *, use_cache: bool, offline: bool) -> dict:
        """Verify an immutable candidate snapshot, or replay its saved response."""
        seconds = audio.frames / audio.rate
        identity = {"segment": segment, "audio_sha256": audio_sha256, "options": OPTIONS,
                    "language": language, "provider": "groq", "endpoint": ENDPOINT,
                    "authorization_namespace": self.config.authorization_namespace}
        cache_key = digest_bytes(canonical_json(identity)) if use_cache else None
        with self._ledger() as db:
            if offline:
                receipt = self._cached(db, cache_key, identity, seconds)
                if receipt is None:
                    raise VerificationDeferred("offline_asr_cache_miss")
                return receipt
            # Serialize only ASR uploads, so concurrent jobs observe cooldowns before sending.
            with (self.directory / "upload.lock").open("ab") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    receipt = self._cached(db, cache_key, identity, seconds)
                    if receipt is not None:
                        return receipt
                    raise VerificationDeferred("concurrent_asr_upload", time.time() + 1) from None
                receipt = self._cached(db, cache_key, identity, seconds)
                if receipt is not None:
                    return receipt
                return self._upload(db, job, cache_key, identity, audio, seconds, language, audio_sha256)

    def _cached(self, db, cache_key, identity, seconds) -> dict | None:
        if cache_key is None:
            return None
        row = db.execute("""SELECT response FROM attempts WHERE cache_key = ? AND outcome = 'ok'
                            ORDER BY id DESC LIMIT 1""", (cache_key,)).fetchone()
        if row is None:
            return None
        try:
            receipt = json.loads(row[0])
            if not isinstance(receipt, dict) or receipt.get("identity") != identity:
                raise ValueError
            _validate_response(receipt.get("response"), seconds)
        except (ValueError, TypeError, RecursionError):
            raise SpeechError("Invalid saved ASR receipt") from None
        return {**receipt, "cached": True}

    def _upload(self, db, job, cache_key, identity, audio, seconds, language, audio_sha256) -> dict:
        if seconds < .01:
            raise SpeechError("Candidate is shorter than the Groq transcription minimum")
        with audio.path.open("rb") as file:
            candidate = file.read(self.config.max_upload_bytes + 1)
        if len(candidate) > self.config.max_upload_bytes or digest_bytes(candidate) != audio_sha256:
            raise SpeechError("Candidate exceeds the Groq upload limit or changed before upload")
        now = time.time()
        reserved = max(MIN_BILLED_SECONDS, math.ceil(seconds))
        self._admit(db, now, reserved)
        env = self.config.api_key_env
        token = os.environ.get(env, "")
        if not re.fullmatch(r"[!-~]+", token):
            raise SpeechError(f"Missing or invalid Groq ASR credential in environment variable {env}")
        with db:
            attempt = db.execute("""INSERT INTO attempts (job, cache_key, sent, audio, reserved, outcome, resume)
                                    VALUES (?, ?, ?, ?, ?, 'in_flight', ?)""",
                                 (job, cache_key, now, seconds, reserved, now + 86400)).lastrowid
        try:
            status, headers, data = self.transcribe(candidate, language, token)
        except (aiohttp.ClientError, OSError, TimeoutError, UnicodeError, ValueError):
            raise VerificationDeferred("groq_transport_outcome_unknown", now + 86400) from None
        reset = None
        if status == 429 or headers.get("x-ratelimit-remaining-requests") == "0":
            reset = time.time() + _reset_delay(headers, time.time())
        receipt = None
        reported_audio = None
        try:
            if status == 429:
                raise VerificationDeferred("groq_rate_limited", reset)
            if status != 200:
                raise SpeechError(f"Groq rejected transcription (HTTP {status})")
            data = _validate_response(data, seconds)
            revision = headers.get("x-model-revision")
            if revision is not None and not re.fullmatch(r"[!-~]{1,256}", revision):
                raise SpeechError("Groq returned an invalid model revision")
            reported_audio = data.get("duration")
            receipt = {"identity": identity, "model_revision": revision, "response": data}
            return {**receipt, "cached": False}
        finally:
            outcome = "ok" if receipt is not None else "rate_limited" if status == 429 else "failed"
            with db:
                db.execute("UPDATE attempts SET outcome = ?, resume = ?, response = ?, reported_audio = ? WHERE id = ?",
                           (outcome, reset, canonical_json(receipt).decode() if receipt and cache_key else None,
                            reported_audio, attempt))

    def usage(self, job: str) -> dict:
        """Report cumulative local reservations for this job, including unknown outcomes."""
        with self._ledger() as db:
            rows = db.execute("SELECT audio, reserved, outcome, cache_key, reported_audio FROM attempts WHERE job = ?",
                              (job,)).fetchall()
        keys = [row[3] for row in rows if row[3] is not None]
        reported = [row[4] for row in rows if row[4] is not None]
        return {"requests": len(rows), "reported_audio_seconds": sum(reported) if reported else None,
                "requests_with_reported_audio_seconds": len(reported), "audio_seconds": sum(row[0] for row in rows),
                "estimated_billed_audio_seconds": sum(row[1] for row in rows),
                "rate_limited": sum(row[2] == "rate_limited" for row in rows),
                "unknown_outcomes": sum(row[2] == "in_flight" for row in rows),
                "failed_requests": sum(row[2] == "failed" for row in rows),
                "repeat_requests": len(keys) - len(set(keys)), "actual_charges": None}
