# md2audio

`md2audio` converts Markdown or plain text into an MP3 with optional SRT
subtitles and waveform video. Microsoft Edge preset voices are the default.
Offline VITS and reference-conditioned synthesis require explicit selection.

## Fidelity-first speech

As of December 2026, we have not found reliable evidence of consistently better
content fidelity than Edge for our long-form Mandarin reading workflow.
We prefer free Edge preset voices and put content accuracy ahead of voice
similarity, expressiveness, and throughput. Edge can still omit, repeat,
or mispronounce text. Reference-conditioned voice cloning is opt-in.
For faithful reading, use [strict speech verification](#verify-synthesized-speech-with-groq-asr).
TTS creates speech. Independent ASR transcribes the generated speech to check it.

- CN-NewsTTS Bench tested 992 difficult written targets. Azure Speech had
  750 correct, 0 wrong, and 242 unknown. Doubao had 872 correct, 34 wrong, and
  86 unknown. Azure led among resolved targets. Doubao led when unknowns
  counted in the denominator. The benchmark tested Azure Speech. Edge's
  backend and model identity are unconfirmed. [June 2026 results](https://github.com/Jayden-X-L/cn-news-tts-bench/blob/main/README.en.md)
- A Japanese dubbing study reported CER of 0.030 for a fixed Edge voice
  and 0.215 for GPT-SoVITS v3. The GPT-SoVITS average covers the six speakers
  with usable synthesis. The study evaluates Japanese dubbing and includes
  no Qwen model. [Dubbing study, Table 5](https://www.mdpi.com/2078-2489/17/10/1044)
- Qwen reports Base results under its own test conditions. Those results
  lack a same-condition comparison with our Edge presets. ASR-derived
  error rates include both recognition and synthesis errors. [Qwen3-TTS evaluation](https://github.com/QwenLM/Qwen3-TTS#evaluation)

```bash
uv sync --extra dev
uv run md2audio input.md -o input.mp3
```

Agents can use the [installation skill](skills/install-md2audio/SKILL.md) to set up and verify the selected backend.

Install the command with uv. Do not pass `--constraints` or `--with edge-tts==...`:
an exact receipt pin is kept by `uv tool upgrade` and blocks later stable releases.

```bash
uv tool install "md2audio @ git+https://github.com/RyderFreeman4Logos/md2audio.git"
```

Edge TTS 7.2.x is rejected (`edge-tts>=7.3.0`). Releases inside that floor,
including a newer 7.3.x, resolve on install. `uv tool upgrade md2audio` moves
them only when the receipt has no exact `constraints` or `--with` pin. An
existing pinned install does not update by itself; replace that receipt once:

```bash
uv tool install --force --upgrade "md2audio @ git+https://github.com/RyderFreeman4Logos/md2audio.git"
```

There is no background updater. Later releases still require that install or
upgrade command. A `PYTHONPATH` entry that contains another `edge-tts` is
imported first and is outside this package constraint.

The default single-speaker workflow remains unchanged:

```bash
md2audio synth input.md --voice zh-CN-YunyangNeural --srt --video
md2audio bundle input.md
```

## Offline TTS on Termux

Use Edge by default. Local VITS can sound poor and mispronounce words more
often. With `--local-tts` alone, md2audio warns and exits with status 2 before
reading input, downloading models or sending text to Edge. Add
`--force-use-tts-model` only when you explicitly want offline synthesis.
The confirmation applies to one invocation. Spell out long option names in
`synth` (also the default command) and `bundle`.

```bash
md2audio input.txt --local-tts --force-use-tts-model -o output.mp3
```

On the first local synthesis, md2audio downloads the default Melo Chinese-English
model (about 167 MB) into `$XDG_DATA_HOME/md2audio/models/vits-melo-tts-zh_en`.
If `XDG_DATA_HOME` is unset, empty, or relative, it uses
`~/.local/share/md2audio/models/` instead. Installation, imports, `--help`, and
Edge synthesis do not download models or runtimes, or touch this data directory.
Later local runs verify and reuse the cached assets without network access. Failed downloads
leave the requested MP3 intact and can be retried with the same command.

Install `ffmpeg` and `libc++` in Termux (`pkg install ffmpeg libc++`). If
`sherpa-onnx-offline-tts` is already on `PATH`, md2audio reuses it. Otherwise,
the first local synthesis automatically downloads the native CLI and its ONNX
library into `$XDG_DATA_HOME/md2audio/native/` (default
`~/.local/share/md2audio/native/`). No manual executable path or `PATH` changes
are needed. Automatic acquisition supports Linux x86_64 (about 28 MB) and
ARM64 Termux on Android 8.1/API 27 or later (about 16 MB). The
[sherpa-onnx v1.13.8 release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v1.13.8)
provides the pinned shared bundles used here. Other platforms can use a
manually installed native CLI on `PATH`. FFmpeg remains a prerequisite and is
not downloaded by md2audio.
Managed native versions contain only the two pinned files. Their cache-relative
library search directories must prevent writes by other users; unsafe caches are
preserved and refused. Safe directory symlinks remain supported.

The default [Melo Chinese-English VITS model](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/vits.html)
has one voice. Omit `--voice` to retain speaker 0. Local volume defaults to
`2.00`, doubling sample amplitude once during MP3 encoding. Override it with
`--volume`, using a nonnegative decimal with at most two decimal places:

```bash
md2audio input.txt --local-tts --force-use-tts-model --volume 1.50 -o output.mp3
```

For more voices, select the free AISHELL3 model with `--local-model aishell3`.
Its first use downloads about 32 MB into the same XDG models directory, under
`vits-icefall-zh-aishell3`. It has 174 voices, selected by numeric `--voice` IDs
0–173; speaker 0 remains the default. This model outputs 8 kHz audio, compared
to Melo's 44.1 kHz output.

```bash
md2audio input.txt --local-tts --force-use-tts-model --local-model aishell3 --voice 10 \
  --volume 2.35 --speed 1.10 --srt -o another-voice.mp3
```

Local TTS defaults to all CPUs available to the process (respecting CPU affinity).
Override with a positive `--threads N`, for example `--threads 4`;
use `--threads 1` to limit CPU use. Serial stages may not use all cores.
`--local-model`, `--volume`, and `--threads` require `--local-tts`. Without `--local-tts`,
synthesis uses Edge. Local synthesis never contacts Edge or falls back to it
on failure. Large volume gains can clip. Downloaded archives and cached asset
files are checked against pinned sizes and SHA256 hashes; if existing cached
data is corrupt, md2audio reports its path and preserves it for manual recovery.

Local mode supports `synth`, `bundle`, subtitles, and video, but currently
rejects `--multi-speaker`. It groups text at sentence breaks into chunks of at
most 400 characters, gives each native process 300 seconds plus up to 5 seconds
for cleanup (reporting unsettled cleanup on failure), and replaces
the requested MP3 only after every chunk and conversion succeeds. The CLI
reloads its model per chunk, adding startup cost on long documents. Subtitles
use measured WAV durations at chunk boundaries and approximate timing within
each chunk; the model does not provide word timestamps.

## Multi-speaker dialogue

Add `--multi-speaker` to parse bold speaker labels that begin a line. Labels
are metadata and are never spoken, including when `--no-strip` is set. A turn
continues through subsequent paragraphs until the next label.

```markdown
**主持人：** 欢迎来到节目。

这一段仍然属于主持人。

**Leopold:** Thanks for having me.
```

### Automatic voice assignment

Automatic mode fetches Edge's voice list once, selects non-deprecated voices
of the requested gender, and assigns one distinct voice to each speaker. The
same seed, speaker order, and available voice list produce the same mapping.

```bash
md2audio synth transcript.md -o transcript.mp3 \
  --multi-speaker \
  --speaker-gender male \
  --speaker-locale zh-CN \
  --seed 42

md2audio bundle transcript.md -o transcript.mp3 \
  --multi-speaker \
  --speaker-gender female \
  --speaker-language zh
```

Use exactly one of `--speaker-locale` (for example, `zh-CN`) or
`--speaker-language` (for example, `zh`) with `--speaker-gender`.

### TOML speaker configuration

For an exact per-speaker mapping, pass a TOML file with `--speaker-config`.
This mode can mix languages, locales, and genders. It is mutually exclusive
with the automatic selectors.

```toml
[speakers."主持人"]
voice = "zh-CN-YunxiNeural"

[speakers.Leopold]
voice = "zh-CN-YunyangNeural"
```

```bash
md2audio synth transcript.md -o transcript.mp3 \
  --multi-speaker \
  --speaker-config speakers.toml \
  --srt --video
```

Quoted TOML keys support Unicode names and spaces. Every detected speaker must
be present; unused config entries cause a warning. The current Edge voice list
is checked once for unavailable or deprecated configured voices.

### Resume cache

Multi-speaker synthesis caches each successful turn's MP3, boundaries, and
identity metadata under `$XDG_CACHE_HOME/md2audio/dialogue/turns/` (or
`~/.cache/md2audio/dialogue/turns/` when `XDG_CACHE_HOME` is unset). Cache keys
include the processed turn text, speaker, voice, and speed, so a rerun only
requests missing or changed turns. Transient Edge and network failures retry a
bounded number of times; after a final failure the completed turn cache remains
while the requested MP3 is left unchanged.

Use `--no-cache` with `--multi-speaker` to force every turn to be synthesized
without reading or writing the cache. For long transcripts such as a 538-turn
Leopold dialogue, keep the default cache enabled: rerun the same command after
an interruption to resume from completed turns instead of starting over.

Multi-speaker MP3 output is an atomic binary concatenation of the MP3 frames
returned by Edge TTS. This assumes Edge returns the same MP3 encoding for each
request, and adds no `ffmpeg` dependency for audio-only output. Subtitle
boundaries are shifted by the preceding turns' MP3 frame duration. When that
duration is unavailable, `md2audio` falls back to the final subtitle boundary.

### Opt-in paced dialogue

Ordinary multi-speaker Edge synthesis is serial by default. Set
`MD2AUDIO_EDGE_CONCURRENCY=2` to allow two simultaneous turns. The only
accepted values are `1` and `2`. Participating processes sharing the same
`$XDG_STATE_HOME/md2audio/edge/` (default `~/.local/state/md2audio/edge/`)
space turn starts and retries by at least 1.5 seconds. This limit applies to
turns submitted to edge-tts. The library may internally split a long turn
into several connections. These settings are conservative local choices,
not a guaranteed service quota.

On a transient failure, including an empty stream or HTTP 429, both workers
back off for at least five seconds and respect Retry-After. The next three
successful attempts run one at a time, spaced at least three seconds apart.
If a wait exceeds five minutes the command fails so it can be resumed later.
The cache records completed turns immediately, even when an earlier turn is
still running. Two-worker mode requires durable, readable checkpoints unless
you explicitly request `--no-cache`. Duplicate turns share the same cache entry. Output audio and
subtitles always follow input order.

A producer with a pinned voice map can precompute a batch while preparing
the remaining text. For example, run these commands with matching cache,
speaker labels, voices, speed and preprocessing.

```bash
export MD2AUDIO_EDGE_CONCURRENCY=2
md2audio synth --multi-speaker --speaker-config speakers.toml --no-strip \
  --edge-prewarm -o batch.mp3 batch.md
md2audio synth --multi-speaker --speaker-config speakers.toml --no-strip \
  -o episode.mp3 episode.md
```

`--edge-prewarm` skips the remote voice-list lookup, accepts unused pinned
voices and requires a working cache. It contacts Edge for missing audio.
The batch MP3 can be discarded. Always run the final command against the
complete document, which rechecks configured voices and cached turns.
Prewarming excludes automatic voice selection, local or external providers,
verification, `--no-cache`, `--video` and `--srt`.

## Verification

For development, run `just install-hooks` after cloning. This selects the tracked
pre-push hook, which fails closed when Lefthook is unavailable.

Tests mock Edge calls and exercise local synthesis with a deterministic native
CLI fixture plus the real FFmpeg executable. They do not use the network or
require a downloaded ONNX model; `ffmpeg` must be installed:

```bash
just check
```

Optional live smoke test (save the dialogue example above as `transcript.md`; this
requires network access to Edge TTS):

```bash
md2audio synth transcript.md -o ~/tmp/dialogue.mp3 \
  --multi-speaker --speaker-gender male --speaker-language en --seed 42
```

## External speech

An external server owns admission, queueing, and inference. md2audio submits
all uncached requests without a client inference limit. Use a server that can
queue an episode's pending requests. FFmpeg is required for external audio
assembly. Install and operate the service separately.

Configure an operator-controlled endpoint and pin its deployed model revision.
Provider URLs may end in `/v1`. Use a private endpoint or an authenticated
HTTPS endpoint that is approved to receive the supplied text and audio.

```toml
# providers.toml
schema_version = 2

[providers.local_hq]
type = "openai-speech"
profile = "qwen3-tts-base"
base_url = "http://127.0.0.1:8000"
model = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
model_revision = "5d83992436eae1d760afd27aff78a71d676296fc"
bearer_token_env = "LOCAL_TTS_API_KEY"
# Optional non-secret deployment or consent namespace:
authorization_scope = "approved-dubbing"
# Optional queue-plus-synthesis deadline (default 86400):
timeout_seconds = 86400
# Optional connection deadline (default 10):
connect_timeout_seconds = 10

[providers.preset_hq]
profile = "preset"
base_url = "http://127.0.0.1:8001"
model = "operator-configured-preset-model"
model_revision = "operator-pinned-revision"
sample_rate = 24000
```

`local_hq` defaults to `qwen3-tts-base`. Other names default to `preset`.
External adapters currently accept `response_format = "wav"` and default speed.
The preset profile accepts the configured model/voice and verifies mono PCM16
at the configured MP3-compatible sample rate (24 kHz by default). It does
not require a bearer token unless `bearer_token_env` is configured.

```bash
md2audio synth input.txt --provider-config providers.toml \
  --provider preset_hq --voice my-server-voice -o output.mp3
md2audio synth dialogue.md --multi-speaker --speaker-config speakers.toml \
  --provider-config providers.toml -o output.mp3
```

Preview explicit routes offline with `md2audio plan INPUT ... --json`. Pass the
same provider and speaker selection flags as `synth`. Show the configured
voice catalog with `md2audio voices --provider-config providers.toml
--speaker-config speakers.toml --json`.

A speaker config can mix preset providers:

```toml
# speakers.toml
schema_version = 2

[speakers.Host]
voice = "zh-CN-YunyangNeural"

[speakers.Guest]
provider = "preset_hq"
voice = "my-server-voice"
```

An omitted speaker provider selects Edge. Within a synthesis invocation, Edge
turns run serially and can overlap external requests. An all-external run never
requests the Edge voice list.

### Ordered segment plans

Use this mode when each translated chunk has its own approved original audio
reference. Obtain authorization for the specific voices, endpoint, and use.
`authorization_ref` identifies that approval and contains no credentials.
The caller verifies consent, reference accuracy, and any disclosure required
for sharing. The MP3 is labeled as reference-conditioned translated speech.

```bash
md2audio capabilities --json
md2audio plan --segment-plan PLAN.json --provider-config providers.toml --json
md2audio synth --segment-plan PLAN.json --provider-config providers.toml -o output.mp3
```

The plan is UTF-8 JSON. Supply the SHA-256 of the reference file in place of
the placeholder.

```json
{
  "schema": "md2audio.segment-plan.v1",
  "provider": "local_hq",
  "target_language": "zh",
  "authorization_ref": "operator-approved-use-001",
  "segments": [
    {
      "id": "c000001",
      "text": "这里是翻译后的原样文本。",
      "reference": {
        "audio_path": "references/c000001.wav",
        "sha256": "<64 lowercase hexadecimal characters>",
        "mode": "icl",
        "source_language": "en",
        "text": "This is the matching transcript from the source audio."
      },
      "source": {
        "start_ms": 1200,
        "end_ms": 6200,
        "reference_start_ms": 2200,
        "reference_end_ms": 6200
      }
    }
  ]
}
```

The array determines output order. IDs must be unique and stable. Start each
ID with a letter or digit. Use at most 128 ASCII letters, digits, periods,
underscores, or hyphens.
Source and reference coordinates are absolute milliseconds on the original
timeline. The reference interval must lie inside its source span. The clip
must match the declared reference duration within 1 ms. Use relative paths
inside the plan directory without symlinks. Optional `speaker`,
`speaker_label`, and `provenance` fields do not affect synthesis.

The Qwen Base profile sends each exact translated text and approved reference
to `POST /v1/audio/speech`. It maps `zh` and `en` to `Chinese` and `English`.
References must be 3–15 seconds of 8–48 kHz mono or stereo PCM16. The client
sends WAV directly or decodes 16-bit FLAC to WAV without resampling.
It checks for unusable signal and excessive clipping. The encoded request
must fit within 4 MiB. For `icl`, provide the exact matching original-language text. For `xvector`,
the client omits the original text. Optional `source_language` is advisory.
The client does not crop references, invent transcripts, or register voices.
Target text and ICL transcripts each have a 500-character Unicode limit.
The client rejects ASCII control characters other than tab and line breaks.
Set `max_input_chars` to a
smaller value when your deployment requires it. Split long inputs upstream.
The profile verifies native 24 kHz mono PCM16 WAV. When the service sends
`X-Model-Revision`, its value must match `model_revision`. For compatible
services that omit the header, the configured revision is authoritative.
A response marked `X-Audio-Truncated: true` fails validation.

To use one approved clip for all turns of an explicit speaker, replace that
speaker's preset `voice` with a reference descriptor. Set `target_language`
and `authorization_ref` at the top of the speaker config. Reference paths are
relative to that config in speaker mode.

```toml
schema_version = 2
target_language = "en"
authorization_ref = "operator-approved-use-001"

[speakers.Guest]
provider = "local_hq"

[speakers.Guest.reference]
audio_path = "references/guest.flac"
sha256 = "<64 lowercase hexadecimal characters>"
mode = "xvector"
```

Offline plan preview verifies every reference and reports ordered request keys
and cache state without an API credential. It omits raw text and audio. The
input hash, prepared WAV hash, approval marker, optional authorization scope,
source interval, exact effective request, provider, and pinned revision
determine reference-conditioned cache identity. No platform speaker identity
or bearer token enters the cache key. The configured service receives the
speech request without the approval marker or local filenames.

Verified native audio and receipts are stored in the private directory
`$XDG_CACHE_HOME/md2audio/external-speech-v1/`, or beneath `~/.cache` by default.
Protect cached synthesized audio as you would the output. Remove the relevant
cache and output artifacts when their authorization expires or is withdrawn.
Temporary reference copies are removed after a normal run. Use `--no-cache`
to bypass persistent reuse. Successful segments remain cached when another
request fails. The destination MP3 is replaced only after ordered assembly
succeeds. The client retries explicit HTTP 429/503 responses up to three total
attempts within the deadline and honors `Retry-After`. Rerun to resume after a
transport error with an unknown server outcome. External SRT cues use measured
segment durations. They do not provide provider word timestamps.

## Verify synthesized speech with Groq ASR

Use strict verification for Edge preset speech or an explicit reference
segment plan. Obtain permission to send the generated speech to Groq.
The verifier sends one generated WAV per request. It uses `whisper-large-v3`
transcription, a language hint from the Edge voice locale or plan, and
`verbose_json` segment timestamps. The request excludes expected text,
glossaries, prompts, and reference clips. The report records the ASR model
and any revision supplied by the server. [Groq speech-to-text](https://console.groq.com/docs/speech-to-text)

Review the provider's data controls before use. Keep reports and caches
private because they contain episode text or speech. [Groq data controls](https://console.groq.com/docs/your-data)

Before setting `free_account_confirmed = true`, confirm that the credential
belongs to an actual Free Plan organization or has external controls that
prevent charges. Verify its current organization quotas in the Groq console,
then set the local caps at or below those quotas, with headroom for other
clients. The program cannot infer billing status from a key or from
response headers. These example caps are operator inputs.

```toml
schema_version = 1
free_account_confirmed = true
authorization_namespace = "approved-podcast-groq"
api_key_env = "GROQ_API_KEY"
requests_per_minute = 10
requests_per_day = 500
audio_seconds_per_hour = 3600
audio_seconds_per_day = 14400
max_upload_bytes = 25000000
```

The optional `api_key_env` names an environment variable and defaults to
`GROQ_API_KEY`. Supply the value to the opted-in process through its
environment. For reference-conditioned TTS, use a separate variable.
Config files contain no credentials. md2audio does not load environment files.

### Verify Edge presets

Use the same text processing options as ordinary synthesis. For dialogue,
use a TOML speaker config that pins each voice. The verifier uses the
supplied mapping without a network voice-list lookup.

~~~sh
md2audio synth --no-strip --voice zh-TW-HsiaoChenNeural script.md \
  --verify --free-tier-only --verification-config verification.toml \
  --verification-report private/report.json -o verified.mp3

md2audio synth --no-strip --multi-speaker --speaker-config speakers.toml dialogue.md \
  --verify --free-tier-only --verification-config verification.toml \
  --verification-report private/dialogue.json -o dialogue.verified.mp3

md2audio verify-report --no-strip --voice zh-TW-HsiaoChenNeural script.md \
  --verification-config verification.toml --verification-report private/report.json \
  -o verified.mp3
~~~

For dialogue validation, pass `--multi-speaker --speaker-config speakers.toml`
and the dialogue file. Use the same speed and preprocessing flags. If you
swap voices, use a fresh output and report for the changed mapping.

The verifier divides long turns at phrase or word breaks. It sends up to
1,024 escaped UTF-8 bytes per Edge request. A long span without a suitable
break stops before synthesis. Edge candidates must decode as complete
24 kHz mono speech. When the client exposes boundary selection, the verifier
requests `SentenceBoundary`. It checks the type, reported text in order,
and timing against decoded audio. Missing events, repeated or wrong
coverage, and invalid timing reject the candidate before upload. A legacy
client can report an unavailable boundary type. Every selected candidate
must pass independent ASR.
Adjacent sentence timings can overlap by up to 50 ms. The verifier still
requires strictly increasing starts and ends within the decoded audio.

For verified `zh-TW-YunJheNeural`, install the OpenCC CLI on PATH.
md2audio applies `s2t.json` after input processing and checks the script
round trip. The report binds the original file bytes and records the
pre-conversion and effective text. The maintainer observed `NoAudioReceived`
for both Simplified and Traditional synthetic text with YunJhe on
`edge-tts` 7.3.1. The explicit Traditional HsiaoChen test succeeded.
Conversion addresses script handling. Voice availability depends on
Edge. Choose a different voice explicitly if the selected voice fails.
[Voice issue and earlier conversion result](https://github.com/RyderFreeman4Logos/md2audio/issues/22)

### Verify synthesized segment plans with Groq ASR

```sh
md2audio synth --segment-plan PLAN.json --provider-config providers.toml \
  --verify --free-tier-only --verification-config verification.toml \
  --verification-report private/report.json -o verified.mp3
```

The verifier shares a quota ledger across local jobs in
`${XDG_CACHE_HOME:-$HOME/.cache}/md2audio/verification-v1`. Keep this location
stable across restarts. Before each upload it reserves one request and the
full WAV duration rounded up, with a 10-second floor. The free upload cap is
25 MB. Local windows roll over 60 seconds, one hour, or 24 hours according
to the limit. The program defers on a 429 or exhausted provider request
quota, honoring `Retry-After` and recognized request reset times. An unknown
reset or an upload interrupted before its outcome is recorded holds new
uploads for 24 hours. Generic request and token headers cannot establish
remaining organization audio seconds. The ledger accounts for this
installation only. It records attempted requests, measured WAV seconds,
reserved seconds, and provider-reported duration when present. Actual
charges are unknown. The verifier uses one configured provider and credential.
Groq publicly lists 20 requests per minute, 2,000 per day, 7,200 audio
seconds per hour, and 28,800 per day for free `whisper-large-v3`.
Those are published ceilings. The account and competing workloads
determine available quota. [Groq rate limits](https://console.groq.com/docs/rate-limits)

Strict verification compares against the exact text sent to TTS. The v1
policy applies canonical Unicode normalization, fullwidth ASCII folding,
whitespace and selected punctuation normalization, and conventional casing
for capitalized words of at least three letters. It preserves numeric values,
decimal points, signs, unit symbols, question marks, and negation. It records
raw and normalized differences, character edit distance, English word edit
distance, and available ASR timing diagnostics. Chinese WER is unavailable.
For `zh-CN` and `zh-TW` Edge presets, `md2audio.lexical.edge.v1` also accepts
an explicit set of script variants and bounded unsigned measurements.
For example, `三毫克` and `3毫克` can agree. Supported numbers are 0 to 99
with up to three fractional digits, with the same digits and an explicit
supported unit. The units are `毫克`, `公克`, `公斤`, `毫升`, `公升`, `公里`,
and `公分`. Edge comparison records the kind of match and flags changes in
numeric, unit, negation, and modality tokens for review. Differences in
signs, negation, units, acronyms, dates, ambiguous script pairs, and
homophones can remain unresolved. Short clips,
names, and code switching can produce Whisper errors. An ASR-consistent
result records lexical agreement with Whisper. It cannot establish that
the speech is free of errors.

The verifier regenerates only a segment with a rejected candidate.
Each attempt uses the same effective text, preset or reference, and
pinned client or revision. The default is two extra
synthesis candidates, adjustable with `--max-verification-retries 0..8`.
The strongest lexical candidate is retained for review. Strict verification
uses single-segment requests and one ASR model. It supports MP3 output.
Generate subtitles or video in a separate step if needed.

### Resume and validate from another application

Read `capabilities --json` for `verification.report_schema`, supported
modes, and exit codes. A verification run emits a short JSON status to
stdout after writing a private `md2audio.verification-report.v1` file.
Argument or preflight errors can exit before producing a new report.

| Exit | Report status | Caller action |
| --- | --- | --- |
| 0 | `verified_asr_consistent` | Validate the report and MP3, then accept the artifact. |
| 3 | `unresolved` | Stop for review. The report records the best candidate and diffs. |
| 4 | `deferred` | Preserve the inputs, caches and report. Retry after `resume_after_unix` when present. |
| 1 | `failed` | Inspect the report reason or stderr. |
| 2 | Argument error | Fix the command. |

Rerun the same command and retain the same report and output paths.
Native candidates and successful ASR evidence are reused. Edge uses a
private candidate cache under `verification-v1/edge-candidates-v1`.
Ordinary output and legacy dialogue cache entries remain usable with
ordinary synthesis. They lack the verified candidate's client and
stream provenance. The ordered plan and saved attempts determine the
remaining work. Use `--verify-offline` to replay
evidence with zero TTS and ASR requests. With `--no-cache`, candidate and
ASR caches are bypassed, while the quota ledger and requested report remain.
Cancellation preserves already written cache entries and quota reservations.

The verifier publishes an MP3 only after all IDs pass, in plan order, and
the encoded file decodes to the selected duration. An existing MP3 is
never replaced by a verified run. Use a fresh destination for changed
speech. If the process dies after MP3 publication and before the report
write, `--verify-offline` rebuilds from cached evidence and attaches the
report only when the rebuilt MP3 hash matches the existing bytes. Recovery
requires the same effective encoder output and available cache entries.

Pass the approved input, report, and output to the offline validator before
accepting an artifact. For a reference-conditioned result, pass the segment
plan and provider config.

```sh
md2audio verify-report --segment-plan PLAN.json --provider-config providers.toml \
  --verification-config verification.toml --verification-report private/report.json \
  -o verified.mp3
```

The validator checks the exact plan-file bytes, effective requests and text,
ordered IDs, selected evidence, candidate digest, and MP3 digest. It returns
JSON containing the following bindings on success.

| Field | Binding |
| --- | --- |
| `plan_file_sha256` | SHA-256 of the raw UTF-8 segment-plan file bytes. Compare directly with the approved file. |
| `plan_sha256` | SHA-256 of the ordered semantic plan entries, each with its ID, native request key and exact text hash. |
| `text_sha256` | SHA-256 of the canonical JSON ordered array of `[id, exact_text]` pairs. |
| `candidate_sha256` | SHA-256 of the canonical JSON ordered selected entries with ID, native WAV SHA-256, text SHA-256 and half-open `start_frame`/`end_frame` boundaries. |
| `output.sha256` | SHA-256 of the published MP3 bytes. `output` also contains decoded frames and sample rate. |

An Edge report uses `synthesis_mode: "edge-preset"` and replaces
`plan_file_sha256` with `input_file_sha256`. It also records `voice_map`.
IDs have the form `turn-000001-split-000001`. Each segment `source`
binds its speaker, preset voice, locale, language hint, speed, and
half-open character span in the effective turn. It contains the
pre-conversion text for that span and hashes of both turn texts.
`tts.client_version` pins the Edge client. The Edge service model revision
is unknown. Validate with the same client and conversion tools.

Each Edge candidate has an `edge_boundary` record. Its fields include
`requested_type`, `observed_types`, `ticks_per_second`, `expected_chars`,
`reported_chars`, `events`, `status`, and `native_audio_sha256`.
Events contain `type`, `offset`, `duration`, and `text` in provider order.
The native digest binds the MP3 from Edge. Candidate `audio_sha256`
binds the decoded WAV checked by ASR. The Edge output uses the same
`output` and `candidate_sha256` fields as a segment-plan report.

Canonical JSON here means compact UTF-8 JSON, with sorted object keys and
Unicode emitted directly. The report includes the per-ID exact text, text
hash, source interval, attempts, selected native audio digest, diagnostics,
coverage, and aggregate metrics. A metadata-only plan edit changes the raw
file hash. Rerun strict synthesis to rebind the existing evidence to the
new plan-file bytes without uploading audio. Treat the report as private
local evidence. For resumed or recovered files, validate the current MP3
and report together before downstream publication.
