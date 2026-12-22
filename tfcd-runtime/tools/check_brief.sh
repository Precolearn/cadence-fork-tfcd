#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dest="${CARGO_TARGET_DIR:-$PWD/native/target}/release"
(cd src/tfcd && sha256sum -c --quiet bin/brief.sha256)
gcc -std=c11 -O2 -Wall -Wextra -Werror -static brief/smoke.c "$dest/libtfcd_brief.a" -o "$dest/tfcd-brief-smoke"
"$dest/tfcd-brief-smoke"
foreign=$(nm -D --undefined-only "$dest/libtfcd_brief.so" | awk '{print $NF}' | sed 's/@.*//' |
    awk '!/^(_ITM_(deregister|register)TMCloneTable|__cxa_finalize|__gmon_start__|memcpy|memmove|memset|memcmp|bcmp)$/')
if [[ -n "$foreign" ]]; then printf 'unexpected imports %s\n' "$foreign" >&2; exit 1; fi
