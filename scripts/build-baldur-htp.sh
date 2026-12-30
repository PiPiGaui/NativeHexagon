#!/bin/sh
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Build the Hexagon HVX skel without linking a host C library into the DSP image.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
src="$here/../package/QcomHtp"
arch=${HEXAGON_ARCH:-v${BH_ARCH:-81}}
if [ -n "${BH_ARCH:-}" ] && [ "$arch" != "v$BH_ARCH" ]; then
    echo "Conflicting HEXAGON_ARCH=$arch and BH_ARCH=$BH_ARCH" >&2
    exit 1
fi
case "$arch" in
    v81) workers=${BH_WORKERS:-8} ;;
    v68|v69|v73|v75|v79) workers=${BH_WORKERS:-1} ;;
    *) echo "HEXAGON_ARCH must be one of v68, v69, v73, v75, v79, v81" >&2; exit 1 ;;
esac
out=${1:-"$here/../out/htp-$arch"}
case "$arch:$workers" in
    v73:[5-8]) echo "SM8550 has four HVX contexts, use BH_WORKERS=1..4" >&2; exit 1 ;;
esac
pick_tool() {
    if [ -n "${1:-}" ]; then printf '%s\n' "$1"; return; fi
    if [ "$2" = ld.lld ] && [ -x /opt/homebrew/opt/lld/bin/ld.lld ]; then
        printf '%s\n' /opt/homebrew/opt/lld/bin/ld.lld
        return
    fi
    if [ -x "/opt/homebrew/opt/llvm/bin/$2" ]; then printf '%s\n' "/opt/homebrew/opt/llvm/bin/$2"; return; fi
    printf '%s\n' "$2"
}
cc=$(pick_tool "${HEXAGON_CLANG:-}" clang)
ld=$(pick_tool "${HEXAGON_LD:-}" ld.lld)
elf=$(pick_tool "${LLVM_READELF:-}" llvm-readelf)
case "$workers" in
    1) set -- ;;
    [2-8])
        : "${QURT_INCLUDE:?point QURT_INCLUDE at the $arch directory containing qurt_thread.h}"
        test -r "$QURT_INCLUDE/qurt_thread.h"
        set -- -I "$QURT_INCLUDE" ;;
    *) echo "BH_WORKERS must be 1 through 8" >&2; exit 1 ;;
esac
mkdir -p "$out/include"
# QuRT inline helpers reference these declarations even without a sysroot.
cat > "$out/include/string.h" <<'HEADER'
#include <stddef.h>
void *memset(void *, int, size_t);
size_t strlcpy(char *, const char *, size_t);
HEADER
if [ -n "${HAP_INCLUDE:-}" ]; then
    test -r "$HAP_INCLUDE/HAP_power.h"
    set -- "$@" -DBH_HAP_POWER -I "$HAP_INCLUDE" -I "$HAP_INCLUDE/stddef"
    cat > "$out/include/stdlib.h" <<'HEADER'
#include <stddef.h>
void *malloc(size_t);
void free(void *);
HEADER
fi
if [ "${BH_HMX_PROBE:-0}" = 1 ]; then
    if [ "$arch" != v73 ] || [ "$workers" -le 1 ]; then
        echo "HMX requires v73 and 2..4 workers" >&2
        exit 1
    fi
    : "${BH_HMX_INC:?specify the SDK HAP include directory}"
    : "${BH_HMX_MC:?specify Qualcomm llvm-mc}"
    printf '%s\n' '#include <stddef.h>' 'void *malloc(size_t);' 'void free(void *);' > "$out/include/stdlib.h"
    set -- "$@" -DBH_HMX_PROBE -I "$BH_HMX_INC" -I "$BH_HMX_INC/stddef"
    "$BH_HMX_MC" -triple=hexagon -mcpu=hexagonv73 -mattr=+hmx -filetype=obj \
        "$src/hmx-v73.s" -o "$out/hmx.o"
    "$cc" --target=hexagon -mv73 -c "$src/hmx-v73-chunks.s" -o "$out/chunks.o"
fi
for unit in kernels skel_entry; do
    "$cc" --target=hexagon "-m$arch" -mhvx -mhvx-length=128b -O3 -ffreestanding \
        -fno-builtin -fPIC -fvisibility=hidden -Wall -fstack-usage "-DBH_WORKERS=$workers" \
        -I "$out/include" "$@" -c "$src/$unit.c" -o "$out/$unit.o"
done
set -- "$out/skel_entry.o" "$out/kernels.o"
if [ "${BH_HMX_PROBE:-0}" = 1 ]; then set -- "$@" "$out/hmx.o" "$out/chunks.o"; fi
name=libbaldur_htp_skel.so
case "${0##*/}" in
    build-qcom-htp.sh) name=libqcom_htp_skel.so ;;
esac
"$ld" -shared -z max-page-size=0x1000 --no-rosegment -z norelro \
    -z separate-loadable-segments --hash-style=sysv -soname="$name" \
    "$@" -o "$out/$name"
"$elf" -lW -d "$out/$name" > "$out/abi.txt"
python3 - "$out/abi.txt" "$out/$name" "$arch" <<'PY'
from pathlib import Path
import sys
header = Path(sys.argv[2]).read_bytes()[:52]
if len(header) != 52 or header[18:20] != b'\xa4\0' or header[36] != int(sys.argv[3][1:], 16):
    sys.exit("unexpected Hexagon ELF machine or architecture")
s = Path(sys.argv[1]).read_text()
segments = [r.split() for r in s.splitlines() if r.strip().startswith("LOAD ")]
if ("5 program headers" not in s or len(segments) != 2 or "NEEDED" in s or
    any(int(a[1], 16) != int(a[2], 16) or int(a[-1], 16) != 4096 for a in segments)):
    sys.exit("unexpected QuRT ELF layout")
print("QuRT ELF layout passed", sys.argv[3])
PY
shasum -a 256 "$out/$name"
