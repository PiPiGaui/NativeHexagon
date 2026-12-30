#!/bin/bash
# Build and run the native ABI, parser, lowering and HTP reference tests.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
out=$(mktemp -d "${TMPDIR:-/tmp}/native-ane-host.XXXXXXXX")
trap 'rm -f "$out"/test_* "$out"/check_*; rmdir "$out"' EXIT
flags=(-Wall -Wextra -Werror -O1 -fsanitize=address,undefined -fno-sanitize-recover=all)
cd "$root/package/NativeANE"
for test in test_native_ane_plan test_native_ane_backend test_qcom_htp_backend test_direct_plan; do
    clang -std=c11 "${flags[@]}" "$test.c" -o "$out/$test"
    "$out/$test"
done
for test in check_baldur_mil_parser test_baldur_mil_lowering; do
    clang++ -std=c++20 "${flags[@]}" BaldurMilParser.cpp BaldurMilLowering.cpp "$test.cpp" -o "$out/$test"
    "$out/$test"
done
cd "$root/package/QcomHtp"
clang "${flags[@]}" check_baldur_htp.c kernels.c skel_entry.c -o "$out/check_htp"
"$out/check_htp"
