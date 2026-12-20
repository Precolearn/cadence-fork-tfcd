#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../native"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
if [[ $(uname -m) == aarch64 ]];then export RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+lse";fi
cargo build --locked --offline --release
dest="$CARGO_TARGET_DIR/release"
opts=()
for word in malloc calloc realloc aligned_alloc posix_memalign free pthread_mutex_lock;do
    opts+=("-Wl,--wrap=$word")
done
gcc -std=c11 -O3 -Werror -Wall -Wextra -fno-omit-frame-pointer -fno-fast-math -static \
    probe.c "$dest/libtfcd_s1.a" "${opts[@]}" -lm -pthread -ldl -o "$dest/tfcd-probe"
readelf -d "$dest/tfcd-probe"
sha256sum "$dest"/{tfcd-probe,libtfcd_s1.so}

gcc -std=c11 -O3 -Werror -Wall -Wextra -fno-fast-math -static replay.c "$dest/libtfcd_s1.a" -lm -pthread -ldl -o "$dest/tfcd-replay"
sha256sum "$dest/tfcd-replay"
cd ../agency
cargo build --locked --offline --release
cd ../src/tfcd
mkdir -p bin
install -m 755 "$dest"/{tfcd-probe,tfcd-replay} bin/
install -m 644 "$dest"/{libtfcd_s1.so,libtfcd_ans.so} .
install -m 644 ../../native/tfcd.h ../../agency/tfcd_ans.h bin/
uname -m >bin/arch
sha256sum bin/tfcd-probe bin/tfcd-replay libtfcd_s1.so libtfcd_ans.so bin/arch >bin/native.sha256
