#!/bin/sh
set -e
cd "$(dirname "$0")"
REPO_ROOT="$(cd ../.. && pwd)"
ENGINE="${BST_BSNN_TARGET_ENGINE:-auto}"
# shellcheck source=/dev/null
. "$REPO_ROOT/tools/lib/prebuild_engine.sh"

DEVICE=""

append_file_content() {
    file_path="$1"
    if [ -r "$file_path" ]; then
        file_content=$(tr '\000' '\n' < "$file_path" 2>/dev/null)
        if [ -n "$file_content" ]; then
            SYSTEM_INFO="$SYSTEM_INFO
$file_content"
        fi
    fi
}

detect_device_from_system() {
    SYSTEM_INFO=""
    append_file_content "/proc/device-tree/compatible"
    append_file_content "/proc/device-tree/model"
    append_file_content "/sys/firmware/devicetree/base/compatible"
    append_file_content "/sys/firmware/devicetree/base/model"
    append_file_content "/etc/os-release"
    system_info_lc=$(printf "%s\n%s" "$SYSTEM_INFO" "$(uname -a 2>/dev/null)" | tr '[:upper:]' '[:lower:]')
    case "$system_info_lc" in
        *a2000*) echo "A2000" ;;
        *a1000*) echo "A1000" ;;
        *c1200*) echo "C1200" ;;
        *) return 1 ;;
    esac
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        -A1000) DEVICE="A1000"; shift ;;
        -C1200) DEVICE="C1200"; shift ;;
        -A2000) DEVICE="A2000"; shift ;;
        --engine) ENGINE="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [-A1000 | -C1200 | -A2000] [--engine auto|top|lite]"
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [ -z "$DEVICE" ]; then
    DEVICE=$(detect_device_from_system || true)
fi
if [ -z "$DEVICE" ]; then
    DEVICE="A1000"
    echo "[Warning] Unable to detect device, fallback to A1000 models"
fi

PLATFORM=$(echo "$DEVICE" | tr '[:upper:]' '[:lower:]')
MODEL_DIR="../../model/${PLATFORM}/pointpillars-${PLATFORM}"
if [ ! -d "$MODEL_DIR" ]; then
    echo "[Error] No pointpillars model package for $DEVICE in this release ($MODEL_DIR)." >&2
    exit 1
fi

mkdir -p ./output
benchmark_engine_finalize
echo "[Info] Device: $DEVICE"

# The banner and the "-> bsnn model inference time : X ms" line are parsed by
# tools/zoo.py; keep their format.
echo "============== Running PointPillars =============="
./prebuild/app/pointpillars-infer -i ../../test_data/000008.bin -m "$MODEL_DIR" -e "$ENGINE" \
    -o ./output/000008_det.txt
