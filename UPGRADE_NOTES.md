# Ubuntu 25.10+ Upgrade Notes

## Issue: "Host is down" error with `arecord`

**Date:** January 2026

**Symptoms:**
After upgrading to Ubuntu 25.10 (or newer), the speech-to-text service may fail to record audio. The `journalctl` logs for `intel-speech-to-text.service` show:
```
arecord: main:850: audio open error: Host is down
```
Additionally, `sudo` may identify that:
```
warning: preserving the entire environment is not supported, `-E` is ignored
```

**Cause:**
Newer versions of `sudo` and system security policies in Ubuntu 25.10 prevent `sudo -E` from fully propagating the user's environment variables. Specifically, `arecord` requires `DBUS_SESSION_BUS_ADDRESS` and `XDG_RUNTIME_DIR` to communicate with the PipeWire/PulseAudio sound server running under the user's session. When these are stripped, `arecord` attempts to connect but fails because it cannot find the session bus.

**Fix Applied:**
The `key_listener.py` script was patched to explicitly pass these environment variables to the subprocess using the `env` command, rather than relying on `sudo -E`.

**Code Change in `key_listener.py`:**
```python
# Old
recording_process = subprocess.Popen(
    ["sudo", "-u", config.TARGET_USER, "-E", "arecord", ...],
    env=env
)

# New
recording_process = subprocess.Popen(
    [
        "sudo", 
        "-u", 
        config.TARGET_USER, 
        "env", 
        f"DBUS_SESSION_BUS_ADDRESS={env.get('DBUS_SESSION_BUS_ADDRESS', '')}",
        f"XDG_RUNTIME_DIR={env.get('XDG_RUNTIME_DIR', '')}",
        "arecord", 
        ...
    ],
    env=env
)
```
