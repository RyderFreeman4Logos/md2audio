---
name: install-md2audio
description: Install the md2audio CLI, select a speech backend, and verify audio synthesis for direct use or an integration such as pod2notion.
---

# Install md2audio

Check for a working `md2audio`, Python 3.10 or later, `uv`, and FFmpeg in the account that will run synthesis. Use the package manager already selected by the user to install missing prerequisites. Keep all three tools in the same environment as the calling service, including inside WSL when pod2notion runs there.

```sh
uv tool install 'md2audio @ git+https://github.com/RyderFreeman4Logos/md2audio.git'
md2audio --help
md2audio synth --help
ffmpeg -version
ffprobe -version
```

If the command is absent after installation, use `uv tool dir --bin` to locate the executable and fix the caller's PATH. Read [speech backends](references/backends.md) to choose a voice and run a small authorized smoke test. Installation and help commands do not download models or send text to a speech provider.

Prefer free Edge preset voices for faithful Mandarin reading. Voice cloning
requires explicit selection. If the user authorizes generated audio uploads
to a free-only Groq account, use strict Edge verification and validate the
report before accepting the MP3. [Fidelity policy and verification commands](https://github.com/RyderFreeman4Logos/md2audio/blob/main/README.md#fidelity-first-speech)
