#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?supply absolute output directory}
mkdir -p "$out"
flags=(-std=c++20 -O2 -arch arm64 -fobjc-arc -Wall -Wextra -Werror -framework Foundation -framework CoreFoundation -framework IOSurface -framework IOKit -framework CoreVideo -framework CoreML package/NativeANE/BaldurMil{Parser,Lowering}.cpp)
clang++ "${flags[@]}" -DNATIVE_ANE_LOCAL_HTP scripts/ane-local-session.mm package/NativeANE/{BaldurANESession,baldur_ane_compare}.mm -o "$out/local"
clang++ "${flags[@]}" scripts/ane-chain-live.mm -o "$out/chain"
for f in local chain; do codesign -f -s - --pagesize 16384 "$out/$f"; done
