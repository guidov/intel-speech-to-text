#!/usr/bin/env bash
# Build whisper.cpp with the Vulkan backend, fetch weights, and create the
# client's Python environment. Everything lands under $STT_PREFIX because the
# root filesystem on this machine is nearly full.
set -euo pipefail

STT_PREFIX="${STT_PREFIX:-/scratch/guido/stt}"
MODEL="${MODEL:-ggml-large-v3-turbo-q8_0.bin}"
PYTHON="${PYTHON:-3.12}"

echo "==> build deps"
# glslc alone is not enough: ggml-vulkan's CMake looks for SPIRV-Headers.
sudo apt-get install -y spirv-headers glslang-tools libvulkan-dev cmake ninja-build

echo "==> whisper.cpp -> $STT_PREFIX/whisper.cpp"
mkdir -p "$STT_PREFIX"
if [ -d "$STT_PREFIX/whisper.cpp/.git" ]; then
    git -C "$STT_PREFIX/whisper.cpp" fetch --depth=1 origin master
    git -C "$STT_PREFIX/whisper.cpp" checkout -f FETCH_HEAD
else
    git clone --depth=1 https://github.com/ggml-org/whisper.cpp.git "$STT_PREFIX/whisper.cpp"
fi

cmake -S "$STT_PREFIX/whisper.cpp" -B "$STT_PREFIX/whisper.cpp/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON \
    -DWHISPER_BUILD_SERVER=ON -DWHISPER_BUILD_TESTS=OFF
cmake --build "$STT_PREFIX/whisper.cpp/build" -j"$(nproc)"

echo "==> weights"
mkdir -p "$STT_PREFIX/models"
[ -f "$STT_PREFIX/models/$MODEL" ] || curl -fSL --progress-bar \
    -o "$STT_PREFIX/models/$MODEL" \
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/$MODEL"

echo "==> client venv"
uv venv "$STT_PREFIX/venv" --python "$PYTHON"
VIRTUAL_ENV="$STT_PREFIX/venv" uv pip install numpy sounddevice evdev requests

echo
echo "==> Vulkan devices seen by ggml (note the index of the Arc card):"
"$STT_PREFIX/whisper.cpp/build/bin/whisper-cli" --help 2>&1 | grep -E "^ggml_vulkan"
echo
echo "If the Arc is not index 1, edit GGML_VK_VISIBLE_DEVICES in"
echo "systemd/whisper-server.service before installing it."
