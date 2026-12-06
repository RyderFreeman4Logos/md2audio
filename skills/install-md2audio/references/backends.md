# Choose a speech backend

In a scratch directory, create a short synthetic input and verify the resulting file with ffprobe before enabling synthesis in an integration.

```sh
printf '%s\n' '这是一次语音测试。' > sample.txt
```

## Edge

Edge is the default backend and sends text to its network service. With the user's permission, test it with:

```sh
md2audio synth sample.txt --voice zh-CN-YunyangNeural -o sample.mp3
ffprobe -v error -show_entries format=duration sample.mp3
```

Choose an available voice for the target language. An isolated uv installation resolves the supported `edge-tts` dependency. If an older installation is pinned incorrectly, follow the [repository install instructions](https://github.com/RyderFreeman4Logos/md2audio/blob/main/README.md). Keep any installed version working until the new candidate passes a smoke check. Clear an unrelated `PYTHONPATH` override from the service environment if it shadows the uv installation.

## Local VITS

Use the [repository's local synthesis instructions](https://github.com/RyderFreeman4Logos/md2audio/blob/main/README.md#offline-tts-on-termux) for supported hosts, model and runtime provisioning, including Android Termux. The initial run can provision model weights and native runtime files. Later synthesis can run offline with the provisioned assets.

```sh
md2audio synth sample.txt --local-tts -o sample.local.mp3
ffprobe -v error -show_entries format=duration sample.local.mp3
```

Use `pod2notion doc --local-tts` for a document. Use `--single-voice --local-tts` when producing an episode audio edition, or set the equivalent bot options. Use a numeric voice ID accepted by the local model. If speech cannot run, keep the translated Markdown and report the missing runtime or backend.
