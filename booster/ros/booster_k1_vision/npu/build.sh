#!/usr/bin/env bash
# Build libk1_npu.so on the K1, beside the models: npu/build.sh OUTPUT_DIRECTORY
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
sdk="${QNN_SDK_ROOT:-/opt/qcom/qirp-sdk}"
g++ -std=c++17 -O3 -Wall -fPIC -shared -I"$sdk/include" "$here/k1_npu.cpp" -ldl -o "${1:?output directory}/libk1_npu.so"
