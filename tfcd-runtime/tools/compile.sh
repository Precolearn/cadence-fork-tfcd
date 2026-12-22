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
gcc -std=c11 -O3 -Werror -Wall -Wextra -fno-fast-math -static soak.c "$dest/libtfcd_s1.a" -lm -pthread -ldl -o "$dest/tfcd-soak"
sha256sum "$dest/tfcd-soak"
gcc -std=c11 -O3 -Werror -Wall -Wextra -fno-fast-math -ffp-contract=off -fPIC -shared signal.c -lm -o "$dest/libtfcd_signal.so"
gcc -std=c11 -O3 -Werror -Wall -Wextra -fno-fast-math -ffp-contract=off -fPIC -shared pulse.c -lm -o "$dest/libtfcd_pulse.so"
gcc -std=c11 -O3 -Werror -Wall -Wextra -fno-fast-math -ffp-contract=off -fPIC -shared pulse_delta.c -lm -o "$dest/libtfcd_delta.so"
gcc -std=c11 -O3 -Werror -Wall -Wextra -fno-fast-math -fno-math-errno -ffp-contract=off -fPIC -shared glimpse.c -lm -o "$dest/libtfcd_glimpse.so"
gcc -std=c11 -O3 -Werror -Wall -Wextra -fno-fast-math -ffp-contract=off -fPIC -shared mesh.c \
    -L"$dest" -Wl,-z,defs -Wl,-rpath,'$ORIGIN' -l:libtfcd_s1.so -lm -o "$dest/libtfcd_mesh.so"
cd ../agency
cargo build --locked --offline --release
cd ../sensor
cargo build --locked --offline --release
cd ../codec
cargo build --locked --offline --release
cd ../order
cargo build --locked --offline --release
cd ../edge
cargo build --locked --offline --release
gcc -std=c11 -O3 -Wall -Wextra -Werror -static emit.c "$dest/libtfcd_edge.a" -o "$dest/tfcd-edge"
cd ../brief
cargo build --locked --offline --release
gcc -std=c11 -O3 -Wall -Wextra -Werror -static emit.c "$dest/libtfcd_brief.a" -o "$dest/tfcd-brief-send"
cd ../src/tfcd
mkdir -p bin
install -m 644 "$dest/libtfcd_brief.so" .
install -m 644 ../../brief/tfcd_brief.h bin/
install -m 755 "$dest/tfcd-brief-send" bin/
sha256sum libtfcd_brief.so bin/tfcd_brief.h bin/tfcd-brief-send >bin/brief.sha256
python3 ../../tools/package_onboard.py
install -m 644 "$dest/libtfcd_edge.so" .
install -m 644 ../../edge/tfcd_edge.h bin/
install -m 755 "$dest/tfcd-edge" bin/
sha256sum libtfcd_edge.so bin/tfcd_edge.h bin/tfcd-edge >bin/edge.sha256
install -m 644 "$dest/libtfcd_order.so" .
install -m 644 ../../order/tfcd_order.h bin/
sha256sum libtfcd_order.so bin/tfcd_order.h >bin/order.sha256
install -m 644 "$dest/libtfcd_decimal.so" .
install -m 644 ../../codec/tfcd_decimal.h bin/
sha256sum libtfcd_decimal.so bin/tfcd_decimal.h >bin/decimal.sha256
install -m 644 "$dest/libtfcd_imu.so" .
install -m 644 ../../sensor/tfcd_imu.h bin/
sha256sum libtfcd_imu.so bin/tfcd_imu.h >bin/imu.sha256
install -m 755 "$dest"/{tfcd-probe,tfcd-replay,tfcd-soak} bin/
install -m 644 "$dest"/{libtfcd_s1.so,libtfcd_ans.so,libtfcd_signal.so} .
install -m 644 "$dest/libtfcd_mesh.so" .
install -m 644 "$dest/libtfcd_pulse.so" .
install -m 644 ../../native/tfcd_pulse.h bin/
sha256sum libtfcd_pulse.so bin/tfcd_pulse.h >bin/pulse.sha256
install -m 644 "$dest/libtfcd_delta.so" .
install -m 644 "$dest/libtfcd_glimpse.so" .
install -m 644 ../../native/tfcd_glimpse.h bin/
sha256sum libtfcd_glimpse.so bin/tfcd_glimpse.h >bin/glimpse.sha256
install -m 644 ../../native/tfcd_delta.h bin/
sha256sum libtfcd_delta.so bin/tfcd_delta.h bin/tfcd_pulse.h >bin/delta.sha256
install -m 644 ../../native/tfcd_mesh.h bin/
sha256sum libtfcd_mesh.so libtfcd_s1.so >bin/mesh.sha256
install -m 644 ../../native/tfcd.h ../../native/tfcd_signal.h ../../agency/tfcd_ans.h bin/
uname -m >bin/arch
sha256sum bin/tfcd-probe bin/tfcd-replay bin/tfcd-soak libtfcd_s1.so libtfcd_ans.so libtfcd_signal.so bin/arch >bin/native.sha256
