# Offline Speech-to-Text for Intel XPU (Wayland)

This is a fork of [omarchy-speech-to-text](https://github.com/michabbb/omarchy-speech-to-text) with Intel XPU optimization

This project reproduces the hands-free dictation setup used on Linux with a Wayland compositor. A dedicated key listener records audio while you hold a hotkey and forwards the audio to OpenAI Whisper installed locally. Once transcription finishes, the recognised text is typed into the focused window via [`ydotool`](https://github.com/ReimuNotMoe/ydotool).

The repository contains ready-to-use Python scripts, configuration templates, and systemd unit files so you can replicate the complete workflow on your own machine.

The nice thing about this framework is that it allows input into any application on the system (because it uses root). While this may have security issues, this would not be possible otherwise.

---

## Two backends

This repo now carries two independent implementations. Both give you the same
hold-Right-Ctrl workflow.

| | `key_listener.py` (original) | `dictate.py` (whisper.cpp) |
|---|---|---|
| engine | OpenAI Whisper (PyTorch) | whisper.cpp 1.9.3 |
| Intel GPU path | XPU / oneAPI | **Vulkan** |
| model | `medium.en` | `large-v3-turbo` q8_0 |
| model residency | loaded once at startup | resident in a separate server |
| privileges | **runs as root** | unprivileged user service |
| memory peak | ~8.5 GB | ~1.5 GB GPU + ~90 MB client |
| capture | `arecord` to `/tmp` | in-process, no temp file |
| typing | `ydotool type` | `ydotool type`, or clipboard + Ctrl+V |
| audio | 16 kHz via ALSA | 16 kHz, resampled by PortAudio |

Prefer `dictate.py`. Vulkan is the better Intel path in 2026 — SYCL is
reported garbled or much slower on Battlemage, and IPEX-LLM is archived.

### On root

The original design needs root because reading `/dev/input/event*` requires
it by default, and the README argued that root is what makes typing into any
application possible. That second part is not so. `udev/70-dictate-input.rules`
grants the `input` group **read-only** access to event devices, and injection
is already handled by `ydotoold`, which runs as your user against `/dev/uinput`.
`dictate.py` therefore reaches every application with no elevated privileges
at all.

Read-only is deliberate. Do not widen the rule to 0660: write access to an
event node permits injecting events into it. `evdev.list_devices()` will
appear to demand it — it calls `is_device(writable=True)` and silently hides
any node it cannot also write — but `InputDevice` opens read-only perfectly
well, so `dictate.py` enumerates devices itself.

### Measured

`samples/jfk.wav`, 11 s of speech, `large-v3-turbo` q8_0:

| backend | cold | warm |
|---|---|---|
| CPU (Ryzen 5 8600G) | ~10.1 s | — |
| AMD 760M iGPU, Vulkan | 1.60 s | 1.21 s |
| **Arc B580, Vulkan** | 1.90 s | **0.51 s** |

Cold runs include Vulkan shader compilation, which the B580 pays more of and
which the resident server pays exactly once. Judge by the warm column. The
original backend has not been benchmarked head-to-head because its Python
environment no longer exists on this machine — see below.

### Install

```bash
./scripts/setup-whispercpp.sh          # build, weights, venv

sudo cp udev/70-dictate-input.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=input

cp systemd/whisper-server.service systemd/dictate.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now whisper-server.service dictate.service
```

These are **user** units (`systemctl --user`), unlike the original's system
units in `/etc/systemd/system`. You must be in the `input` group; you already
are if `groups` lists it, and no logout is needed after `udevadm trigger`.

```bash
python dictate.py --list-keys       # which keyboards are readable
python dictate.py --once FILE.wav   # transcribe a file and print it
journalctl --user -u dictate -f     # watch it work
```

Settings live in `dictate.toml`.

Text is delivered with `ydotool type` by default, which works in terminals and
browsers alike. `mode = "paste"` is faster for long text; set `paste_key` to
whatever the target binds, since most terminals want Ctrl+Shift+V rather than
Ctrl+V and zsh reads Ctrl+V as quoted-insert. `mode = "clipboard"` copies
without delivering.

### Why paste mode uses xclip on GNOME

Setting the Wayland clipboard needs a serial from a focused surface unless the
compositor offers a data-control protocol. Mutter offers neither
`zwlr_data_control_manager_v1` nor `ext_data_control_manager_v1`, so `wl-copy`
gets its serial the only way left to it: it opens a real `xdg_toplevel` titled
"wl-clipboard", takes keyboard focus, sets the selection, and destroys the
window. That is a visible flicker on every paste — twice per dictation with
`restore_clipboard = true` — and it briefly steals focus from the window the
paste keystroke is aimed at.

This is true of `wl-paste` as well, which is the part that is easy to miss:
*receiving* the selection needs keyboard focus for the same reason setting it
does, so reading the clipboard opens exactly the same window as writing it.
Verifying an xclip write by reading it back with `wl-paste` therefore puts the
flash straight back. The reader is paired to the writer and never mixed.

An X11 selection owner needs no focus at all; it owns an unmapped window. Since
mutter mirrors the X CLIPBOARD into the Wayland selection, `xclip` does the same
job with nothing appearing on screen, and far faster: ~8 ms to set and verify,
against ~125 ms for the wl-clipboard pair. `clipboard_tool = "auto"` prefers `xclip` when `DISPLAY` is
set and falls back to `wl-copy` otherwise. Force one with
`clipboard_tool = "xclip"` or `"wl-copy"`.

On the xclip path the write is verified against the X selection — all that can
be seen without opening a window — which leaves mutter's mirroring of that into
the Wayland selection as the one unverified link. It is event-driven and
ordered ahead of the keystroke (spawning `ydotool` alone costs ~27 ms), and
`paste_settle_ms` is the dial to turn if a paste ever delivers the previous
dictation.

Because that fallback depends on the session environment, `dictate.service` is
`WantedBy=graphical-session.target`. Started from `default.target` it wins the
race against GNOME importing `DISPLAY`, `WAYLAND_DISPLAY` and `XAUTHORITY` into
the user manager, and then neither the clipboard tools nor `ydotool` can find
the session.

Audible cues are per-event: `sound = ["start", "done", "error"]`, or `true` /
`false` for all or nothing. The default is `["start"]` — the "done" blip is
easy to mistake for a terminal bell, and the text appearing already tells you
it worked.

### Where the time goes, and two optimisations not to make

Latency is almost independent of how long you speak:

| audio | latency |
|---|---|
| 3.2 s of speech | 445 ms |
| 11 s of speech | 502 ms |

Whisper pads every utterance to a fixed 30-second window and encodes all of
it, so roughly 445 ms here is constant encode cost and decode contributed
only ~57 ms across four times the speech. Anything that speeds up *decode*
therefore has little to offer this workload.

**Do not reduce `audio_ctx`.** Shrinking the encoder window is the one large
speed lever, and it looks free:

| audio_ctx | jfk.wav (11 s) | short command |
|---|---|---|
| 1500 (default) | 541 ms | 447 ms |
| 1000 | 342 ms | 267 ms |
| 768 | 285 ms | 202 ms |

It is not free. At `-ac 1000` a 16-second sample degenerates into repetition
loops, non-deterministically. Four runs over byte-identical input:

```
run 1: ...purple elephant marmalade. Purple elephant marmalade.
run 2: ...marmalade. Purple elephant marmalade. Purple elephant marmalade.
       The final words of this recording are purple elephant marmalade. ...
run 3: ...purple elephant marmalade.                      <- correct
run 4: ...marmalade. Purple elephant marmalade. Purple elephant marmalade.
```

One clean run in four. Cutting the encoder's context makes the decoder lose
its place near the window boundary. Short utterances usually survive, which
is what makes this trap attractive: it looks like a 1.6x win until someone
dictates a paragraph. `-ac 768` also began dropping words on short audio
("List the files" became "List ma files"). The default of 1500 stays.

**Mesa 26.1.7 will not do much for dictation.**
[llama.cpp discussion #27777](https://github.com/ggml-org/llama.cpp/discussions/27777)
reports Vulkan throughput on the B580 roughly doubling with Mesa 26.1.7 over
26.0.8. That measurement is token generation, which is pure decode -- about
10% of an utterance here, so even a doubling saves perhaps 25 ms of 445. It
is well worth doing for Ollama or llama.cpp on this machine, just not for
this program. Mesa is also the display driver and 26.1.7 needs a PPA on
Ubuntu 26.04, so snapshot before upgrading.

### Choosing the Vulkan device

`ggml_vulkan` enumerates the AMD 760M iGPU as device 0 and the Arc B580 as
device 1, and defaults to 0 — which is 2.4x slower here. `whisper-server` has
no device flag, so the unit sets `GGML_VK_VISIBLE_DEVICES=1`. Verify with:

```bash
journalctl --user -u whisper-server | grep -A1 "Vulkan devices"
```

Re-check that index if you ever add or remove a GPU.

---

## Known broken: the original backend's interpreter

`config.py` and the three units in `/etc/systemd/system` point at
`/home/guido/anaconda3/envs/intel-stt/bin/python`. `~/anaconda3` is a symlink
to `/scratch/guido/anaconda3`, which no longer exists — the Anaconda install
was replaced by `/scratch/guido/miniconda3`, and the `intel-stt` environment
did not come with it. Every one of those services now fails at exec.

`intel-speech-to-text.service` last ran successfully on 27 Feb 2026. To revive
that path rather than use `dictate.py`, recreate the environment under
miniconda and update `PYTHON_VENV` in `config.py` plus `ExecStart` in the
unit files. The XPU route itself is fine: `torch 2.13.0+xpu` in
`/scratch/guido/miniconda3/envs/vllm-xpu` reports the B580 from
`torch.xpu.is_available()` with no IPEX imported at all.

That last point matters for rebuilding the environment. PyTorch has supported
Intel GPUs natively since 2.8, so IPEX is no longer needed for Battlemage.
Both backends previously imported it unconditionally and exited if it was
missing; they now treat it as optional, calling `ipex.optimize()` only when
it is importable. `requirements.txt` no longer pins it -- the old pin was
cp312-only and would not have matched a current torch anyway.

---

## Features

- **Hold-to-talk workflow** – press and hold a configurable key (e.g., Right Ctrl) to record; release to transcribe and type the text.
- **Wayland-compatible typing** – uses `ydotool` instead of `xdotool`, so it works on Sway, Hyprland, GNOME, KDE, etc.
- **Offline Intel XPU-accelerated transcription** – powered by OpenAI Whisper running locally with Intel Extension for PyTorch (IPEX) optimizations for Intel GPUs.
- **Dynamic keyboard detection** – includes helper script for automatic keyboard device discovery.
- **Systemd integration** – both the key listener and `ydotoold` daemon are managed as services and start automatically after boot.

---

## Repository Layout

```
.
├── dictate.py               # whisper.cpp client: evdev hotkey -> server -> paste
├── dictate.toml             # Settings for dictate.py
├── scripts/
│   └── setup-whispercpp.sh  # Build whisper.cpp+Vulkan, fetch weights, make venv
├── udev/
│   └── 70-dictate-input.rules   # Read-only evdev access for the 'input' group
│
├── config.example.py        # Template with all tunable settings (original backend)
├── key_listener.py          # Root hotkey listener (records audio, launches STT)
├── detect_keyboard.py       # Helper script for keyboard device detection
├── requirements.txt         # Python dependencies (original backend)
├── intel-speech-to-text     # Whisper transcription + ydotool typing
├── systemd/
│   ├── whisper-server.service        # whisper.cpp server, user unit
│   ├── dictate.service               # dictate.py client, user unit
│   ├── intel-speech-to-text.service  # Service for key_listener.py
│   └── ydotoold.service              # ydotool daemon with boot sequencing fix
└── LICENSE
```

Copy `config.example.py` to `config.py` and adjust it for your environment before starting the services.

---

## Prerequisites (Arch Linux)

1. **Audio & input utilities**
   ```bash
   sudo pacman -S alsa-utils python-evdev
   ```
2. **Wayland automation tools**
   ```bash
   sudo pacman -S ydotool
   ```
   > `ydotool` lives in the `community` repository. If you are using another distribution, install it from your package manager or build from source.
3. **Optional key remapping** – if you plan to trigger dictation with a mouse button or unusual key, install a remapper such as `input-remapper` or Sway/Hyprland keybinds.
4. **Python 3.10+** – required for the virtual environment.

## Prerequisites (Ubuntu)

1. **Audio & input utilities**
   ```bash
   sudo apt update
   sudo apt install alsa-utils python3-evdev
   ```
2. **Wayland automation tools**
   ```bash
   sudo apt install ydotool
   ```
3. **Optional key remapping** – if you plan to trigger dictation with a mouse button or unusual key, install a remapper such as `input-remapper`.
4. **Python 3.10+** – required for the virtual environment.

> **Intel XPU acceleration:** Intel Arc GPUs, integrated graphics (iGPU), and other Intel XPU hardware are supported with Intel Extension for PyTorch (IPEX) for significant performance improvements. The system will automatically detect available Intel XPU hardware at runtime and apply optimizations. You can configure the behavior using the `WHISPER_DEVICE` setting in `config.py`:
> - `auto` (default): automatically detect and use XPU if available, otherwise CPU
> - `cpu`: force CPU usage (may be faster for small models)
> - `xpu`: force Intel XPU usage (will fail if not available)

---

## Installation

### 1. Configure Python environment

```bash
python -m venv venv
source venv/bin/activate
pip install --upgrade pip wheel
pip install -r requirements.txt
```

The default `requirements.txt` includes Intel XPU optimizations with Intel Extension for PyTorch (IPEX):
- `torch` - PyTorch with Intel XPU support
- `intel-extension-for-pytorch` - Intel optimizations for PyTorch
- `openai-whisper` - CPU/GPU accelerated Whisper implementation

### 2. Prepare `config.py`

```bash
cp config.example.py config.py
```

Edit `config.py` and review every option:

- `TARGET_USER` – the desktop user that owns the Wayland session (receives typed text).
- `DEVICE_PATH` – the `/dev/input/event*` device that should trigger recording. The application now includes dynamic device detection that will automatically find your keyboard device at runtime if the configured path doesn't exist, but you can still use `sudo evtest` to discover the correct device and key codes.
- `TRIGGER_KEYCODE` – the key code reported by `evtest` while you press the hotkey (default: `KEY_RIGHTCTRL`).
- `AUDIO_FILE` – temporary WAV file location (default `/tmp/recorded_audio.wav`).
- `PYTHON_VENV` & `SPEECH_TO_TEXT_SCRIPT` – paths to the interpreter and transcription script. Defaults assume the project lives in `/opt/speech-to-text`.
- `WHISPER_MODEL_SIZE` / `WHISPER_COMPUTE_TYPE` – pick another model (e.g. `tiny`, `medium`) or precision if desired.
- `WHISPER_DEVICE` – set to `auto`, `cpu`, or `xpu`. When `auto`, will detect and use Intel XPU if available, otherwise CPU. When `xpu`, will force Intel XPU usage (will fail if not available).
- `YDOTOOL_SOCKET` – matches the socket path created by the systemd unit (`/run/user/<uid>/.ydotool_socket`).

For dynamic device detection, you can optionally run the helper script to identify your keyboard:
```bash
sudo python detect_keyboard.py
```
This script will scan for input devices and identify keyboard devices with the trigger key.

### 3. Install systemd units

Copy the service files and adjust them for your UID/GID and project path.

```bash
sudo install -m 0644 systemd/ydotoold.service /etc/systemd/system/ydotoold.service
sudo install -m 0644 systemd/intel-speech-to-text.service /etc/systemd/system/intel-speech-to-text.service
```

Edit `/etc/systemd/system/ydotoold.service`:

- Replace every occurrence of `1000` with your user’s numeric UID and GID (see `id -u`, `id -g`).
- Update the socket path if you changed it in `config.py`.

Edit `/etc/systemd/system/intel-speech-to-text.service`:

- Update `WorkingDirectory` and `ExecStart` so they match the absolute project path and Python interpreter inside your virtual environment.

Reload systemd and enable the services:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now ydotoold.service
sudo systemctl enable --now intel-speech-to-text.service
```

### 4. Verify services

- Ensure `ydotoold` created the socket:
  ```bash
  ls -l /run/user/<uid>/.ydotool_socket
  ```
- Monitor logs:
  ```bash
  journalctl -u ydotoold.service -b
  journalctl -u intel-speech-to-text.service -b
  ```

The key listener should log that it is watching `KEY_RIGHTCTRL` (or whichever key you configure) and transitions through recording and transcription when you test it.

---

## How It Works

```
┌──────────────────────────┐
│ key_listener.py (root)   │
│  • watches DEVICE_PATH   │
│  • starts/stops arecord  │
│  • calls speech_to_text  │
└────────────┬─────────────┘
             │ WAV file
             ▼
┌──────────────────────────┐
│ intel-speech-to-text (root) │
│  • loads OpenAI Whisper  │
│  • transcribes segments  │
│  • uses ydotool type     │
└────────────┬─────────────┘
             │ text events via ydotool
             ▼
      Active application
```

Key points:

- `key_listener.py` must run as root to read `/dev/input` and to interact with `sudo -u <user> arecord`. The actual audio capture happens as the unprivileged desktop user, so PulseAudio/PipeWire routing behaves normally.
- `intel-speech-to-text` runs as root but inherits the user’s runtime environment (`XDG_RUNTIME_DIR`, Wayland display) so `ydotool` can access the compositor socket. The service fixes a boot timing race by ensuring the user runtime directory exists before `ydotoold` starts.
- **Intel XPU Acceleration**: The system automatically detects available Intel XPU hardware and applies Intel Extension for PyTorch (IPEX) optimizations for maximum transcription speed.
- **Dynamic Keyboard Detection**: The system automatically detects keyboard devices at runtime if the configured path doesn't exist.

---

## Testing Without systemd

You can run everything manually before enabling the units:

```bash
sudo ./venv/bin/python key_listener.py
```

Then hold the configured hotkey. You should see logs similar to:

```
INFO: Starting audio recording
INFO: Recording started with PID ...
INFO: Stopping audio recording
INFO: Running speech-to-text
INFO: Recognised: ...
INFO: Typed text successfully
```

If typing fails, check that `ydotoold` is running and the socket path matches `config.py`.

---

## Troubleshooting

- **`Error: [Errno 19] No such device`** – `DEVICE_PATH` in `config.py` is wrong or the device id changes between boots. The application now includes dynamic device detection that will automatically find your keyboard device at runtime if the configured path doesn't exist. If automatic detection fails, you can manually run `sudo evtest` or use the helper script `python detect_keyboard.py` to find your keyboard device and update the path.
- **`failed to connect socket '/run/user/1000/.ydotool_socket'`** – `ydotoold` did not start or the runtime directory was re-created after boot. Confirm the service uses the modified unit provided here.
- **`arecord` command fails** – install `alsa-utils` and confirm the microphone works (`arecord -f S16_LE -r 16000 test.wav`).
- **Whisper model loads slowly** – larger models can take several seconds. Consider the `tiny` or `base` model for faster start.
- **Typing lag** – `ydotool` sends events sequentially. If performance is an issue, experiment with the `ydotool type --delay` flag by modifying `intel-speech-to-text`.

---

## Model Cache Management

Whisper models are downloaded once and cached locally in `~/.cache/whisper`.
- **Model files**: Each model is a `.pt` file (e.g., `medium.en.pt`, `small.en.pt`)
- **Storage**: Models range from ~73MB (tiny) to ~1.5GB (medium/large)

To free up disk space:
```bash
# List cached models and their sizes
ls -lh ~/.cache/whisper/

# Delete specific model
rm ~/.cache/whisper/medium.en.pt

# Delete all cached models
rm -rf ~/.cache/whisper/
```

Models will be re-downloaded automatically when needed.

---

## Security Notes

- Both services run as root. Restrict access to the repository directory and review the scripts before installing on production machines.
- `key_listener.py` invokes `sudo -u <TARGET_USER> arecord ...`. Ensure the root account can run `sudo` without prompting (the default for root).
- The scripts type whatever Whisper recognises. Consider adding keyword filtering if you plan to use it in sensitive contexts.

---

## License & Credits

Distributed under the MIT License (see `LICENSE`). The original idea and much of the inspiration comes from [CDNsun’s “Speech-to-Text for Ubuntu” article](https://blog.cdnsun.com/speech-to-text-for-ubuntu/); this repository adapts that work for Systemd Linux + Wayland with additional boot-order fixes.
