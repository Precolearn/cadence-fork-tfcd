#!/usr/bin/env bash
# Re-run experiments in a fresh directory. No remote data fetches or host configuration changes.
set -euo pipefail
if [[ $# -ne 2 ]]; then
    printf 'Usage: bash tools/study.sh NEW_OUTPUT_DIRECTORY CACHED_INPUT_DIRECTORY\n' >&2
    exit 2
fi
out=$(realpath -m -- "$1")
data=$(realpath -e -- "$2")
if [[ ${TFCD_CIRCUIT:-} == 1 ]];then TFCD_JOINT=1; fi
if [[ ${TFCD_JOINT:-} == 1 ]];then TFCD_SELECTIVE=1; fi
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for name in har.zip motion.zip dsads-uci.zip strokes.zip; do
    [[ -r "$data/$name" ]] || { printf 'Missing input %s\n' "$name" >&2; exit 2; }
done
if [[ -n "${TFCD_GUEST_KERNEL:-}" ]]; then
    [[ -f "$TFCD_GUEST_KERNEL" && -r "$TFCD_GUEST_KERNEL" ]] || {
        printf 'Unreadable guest kernel %s\n' "$TFCD_GUEST_KERNEL" >&2
        exit 2
    }
    for cmd in busybox cpio qemu-system-x86_64 mkfs.ext4 ldd; do
        command -v "$cmd" >/dev/null || {
            printf 'Missing guest tool %s on PATH. Activate Python before adding guest tools.\n' "$cmd" >&2
            exit 2
        }
    done
fi
mkdir -m 700 -- "$out"
mkdir -m 700 -- "$out/logs"
t0=$SECONDS
execute_trial(){
    local name=$1
    shift
    printf '%5d s   %s\n' "$((SECONDS-t0))" "$name"
    "$@" > "$out/logs/$name.log" 2>&1 || { tail -n 18 "$out/logs/$name.log" >&2; return 1; }
}
execute_trial build bash tools/compile.sh
execute_trial self-test python -m tfcd.cli self-test
if [[ -d "$data/grounded/source" ]]; then
    execute_trial grounded bash tools/replay_scenes.sh "$data/grounded/source" "$out/grounded"
fi
if [[ ${TFCD_DOORS:-} == 1 ]]; then
    execute_trial doors bash tools/replay_doors.sh "$data/doors/wheels" "$out/doors"
fi
if [[ -r "$data/scan.zip" ]]; then
    for n in 1 2; do
        execute_trial "syntax-$n" env PYTHONHASHSEED=$((817+99*n)) python tools/scan_eval.py "$data/scan.zip" "$out/syntax-$n"
        execute_trial "syntax-revision-$n" env PYTHONHASHSEED=$((6319+791*n)) python tools/syntax_revision.py "$data/scan.zip" "$out/syntax-$n" "$out/revision-$n"
    done
    diff -qr "$out/syntax-1" "$out/syntax-2"
    diff -qr "$out/revision-1" "$out/revision-2"
fi
execute_trial utter-3 env PYTHONHASHSEED=32273 python tools/utter_replay.py "$out/utter-3"
execute_trial utter-4 env PYTHONHASHSEED=32274 python tools/utter_replay.py "$out/utter-4" --tape "$out/utter-3/nibbles.bin"
diff -qr "$out/utter-3" "$out/utter-4"
for n in 1 2; do
    execute_trial "recollection-$n" env PYTHONHASHSEED=$((37 + n * 293)) python tools/recollection_eval.py "$out/utter-3" "$out/recollection-$n"
done
diff -qr "$out/recollection-1" "$out/recollection-2"
for n in 1 2; do
    execute_trial "relay-$n" env PYTHONHASHSEED=$((37 + n * 293)) python tools/relay_eval.py "$out/recollection-1" "$out/relay-$n"
done
diff -qr "$out/relay-1" "$out/relay-2"
for n in 1 2; do
    execute_trial "spotcheck-$n" env PYTHONHASHSEED=$((37 + n * 293)) python tools/spotcheck_eval.py "$out/relay-1" "$out/spotcheck-$n"
done
diff -qr "$out/spotcheck-1" "$out/spotcheck-2"
python tools/spot_history.py "$out/spotcheck-1" "$out/spot-history.json"
for n in 1 2; do
    execute_trial "intake-$n" env PYTHONHASHSEED=$((139+n*118)) python tools/intake_recovery.py "$out/intake-$n"
done
for n in 1 2; do
    extra=()
    if [[ "$n" == 1 ]]; then extra+=(--verify); fi
    execute_trial "motifs-$n" python tools/motifs_eval.py "$out/motifs-$n" "${extra[@]}"
    execute_trial "play-$n" python tools/play_eval.py "$out/motifs-$n" "$out/play-$n"
done
diff -qr "$out/motifs-1" "$out/motifs-2"
diff -qr "$out/play-1" "$out/play-2"
if [[ -r "$data/household-uci.zip" ]]; then
    for n in 1 2;do
        extra=()
        if [[ "$n" == 1 ]]; then extra+=(--verify); fi
        execute_trial "analogy-$n" python tools/analogy_eval.py "$data/household-uci.zip" "$out/analogy-$n" "${extra[@]}"
        if [[ -r "$data/tetouan-uci.zip" ]]; then
            execute_trial "rest-$n" python tools/rest_eval.py "$data/tetouan-uci.zip" "$data/household-uci.zip" "$out/rest-$n" "${extra[@]}"
            execute_trial "life-$n" python tools/life_eval.py "$out/motifs-$n" "$out/rest-$n" "$out/life-$n"
        fi
    done
    diff -qr "$out/analogy-1" "$out/analogy-2"
    cmp src/tfcd/data/electric.bin "$out/analogy-1/electric.bin"
    if [[ -r "$data/tetouan-uci.zip" ]]; then
        diff -qr "$out/rest-1" "$out/rest-2"
        diff -qr "$out/life-1" "$out/life-2"
    fi
fi
if [[ "${TFCD_PACED_CLOCK:-}" == 1 ]]; then
    execute_trial paced-pilot python tools/paced_eval.py "$data/dsads-uci.zip" --pilot --archive "$out/paced-pilot"
    execute_trial paced python tools/paced_eval.py "$data/dsads-uci.zip" --archive "$out/paced"
fi
execute_trial age-proof python tools/check_age.py --output "$out/age-formal.json"
execute_trial age-logical python tools/age_trials.py "$out/age-logical"
execute_trial age-logical-audit python tools/age_eval.py "$out/age-logical"
if [[ "${TFCD_PACED_AGE:-}" == 1 ]]; then
    execute_trial age-paced python tools/age_trials.py "$out/age-paced" --paced
    execute_trial age-paced-audit python tools/age_eval.py "$out/age-paced"
fi
for n in 1 2; do
    suffix=""
    if [[ $n == 2 ]]; then suffix="-repeat"; fi
    execute_trial "habitat$suffix" python tools/habitat_eval.py --output "$out/habitat$suffix.json"
    execute_trial "habitat-routes-$n" python tools/forage_eval.py --archive "$out/routes-$n"
done
cmp "$out/habitat.json" "$out/habitat-repeat.json"
for n in 1 2; do
    execute_trial "roam-$n" python tools/roam_eval.py "$out/roam-$n"
done
diff -qr "$out/roam-1" "$out/roam-2"
for n in 1 2; do
    execute_trial "diary-$n" python tools/diary_eval.py "$out/diary-$n"
done
diff -qr "$out/diary-1" "$out/diary-2"
if [[ "${TFCD_OBSERVER_CLOCK:-}" == 1 ]]; then
    execute_trial observer-pilot python tools/observer_recovery.py "$out/observer-pilot" --pilot
    for n in 1 2;do
        execute_trial "observer-$n" python tools/observer_recovery.py "$out/observer-$n"
    done
fi
if [[ -r "$data/pamap2-uci.zip" ]]; then
    execute_trial pam-quality python tools/natural_source.py "$data/pamap2-uci.zip" --output "$out/pam-quality.json"
    for n in 1 2; do
        execute_trial "natural-$n" python tools/natural_eval.py "$data/pamap2-uci.zip" --quality "$out/pam-quality.json" --output "$out/natural-$n"
        execute_trial "delta-$n" python tools/delta_eval.py "$data/pamap2-uci.zip" --quality "$out/pam-quality.json" --reference "$out/natural-$n/natural.json" --archive "$out/delta-$n"
        execute_trial "optional-$n" python tools/optional_eval.py "$data/pamap2-uci.zip" --memory "$out/natural-$n" --output "$out/optional-$n.json"
    done
    cmp "$out/natural-1/natural.json" "$out/natural-2/natural.json"
    cmp "$out/delta-1/delta.json" "$out/delta-2/delta.json"
    cmp "$out/optional-1.json" "$out/optional-2.json"
    if [[ -r "$data/mhealth-uci.zip" ]]; then
        inputs=("$data/mhealth-uci.zip" "$data/pamap2-uci.zip")
        if [[ ${TFCD_LISTEN_CLOCK:-} == 1 || ${TFCD_CHRONICLE:-} == 1 || ${TFCD_SELECTIVE:-} == 1 || ${TFCD_AGENT:-} == 1 || ${TFCD_TIMING:-} == 1 ]]; then
            mkdir -m 700 "$out/listen"
            execute_trial listen-input python tools/listen_source.py "${inputs[@]}" "$out/listen/input"
        fi
        if [[ ${TFCD_SELECTIVE:-} == 1 ]]; then
            execute_trial selective-1 python tools/selective_eval.py "$out/listen/input" "$out/listen/selective-1"
            execute_trial selective-2 python tools/selective_eval.py "$out/listen/input" "$out/listen/selective-2" --reverse
            diff -qr "$out/listen/selective-1" "$out/listen/selective-2"
            execute_trial attend-1 python tools/attend_eval.py "$out/listen/input" "$out/listen/attend-1" "$out/listen/selective-1/report.json"
        fi
        if [[ ${TFCD_JOINT:-} == 1 ]]; then
            declare -a order=()
            for n in 1 2; do
                if [[ $n == 2 ]];then order=(--reverse); fi
                execute_trial "joint-$n" python tools/joint_eval.py "$out/listen/input" "$out/listen/joint-$n" "$out/listen/selective-1/report.json" "${order[@]}"
            done
            diff -qr "$out/listen/joint-1" "$out/listen/joint-2"
            execute_trial joint-audit python tools/joint_eval.py "$out/listen/input" "$out/listen/joint-1" "$out/listen/selective-1/report.json" --audit
        fi
        if [[ ${TFCD_CIRCUIT:-} == 1 ]]; then
            execute_trial circuit-1 python tools/circuit_eval.py "$out/listen/circuit-1"
            execute_trial circuit-2 python tools/circuit_eval.py "$out/listen/circuit-2" --reverse
            diff -qr "$out/listen/circuit-1" "$out/listen/circuit-2"
            execute_trial circuit-audit python tools/circuit_eval.py "$out/listen/circuit-1" --audit --joint "$out/listen/joint-1"
        fi
        if [[ ${TFCD_CHRONICLE:-} == 1 || ${TFCD_AGENT:-} == 1 || ${TFCD_TIMING:-} == 1 ]]; then
            chronicle_folder="$out/listen/chronicle"
            mkdir -m 700 "$chronicle_folder"
            for stream in sync queued; do
                execute_trial "chronicle-$stream" python tools/chronicle_stream.py "$out/listen/input" "$chronicle_folder/$stream" "$stream"
            done
            execute_trial chronicle python tools/chronicle_eval.py "$out/listen/input" "$chronicle_folder" "$out/chronicle.json"
        fi
        if [[ ${TFCD_AGENT:-} == 1 || ${TFCD_TIMING:-} == 1 ]]; then
            agent_folder="$out/listen/agent"
            mkdir -m 700 "$agent_folder"
            execute_trial agent-restart python tools/agent_restart.py "$agent_folder/cuts"
            for arm in reduced practice json; do
                execute_trial "agent-$arm" python tools/agent_stream.py "$out/listen/input" "$agent_folder/$arm" "$arm"
            done
            execute_trial agent python tools/agent_replay.py "$out/listen/input" "$agent_folder" "$chronicle_folder/sync"
        fi
        if [[ ${TFCD_TIMING:-} == 1 ]]; then
            execute_trial example python tools/listen_example.py "$out/listen/input/m1.xz"
            for t in 1 2; do
                execute_trial "timing-$t" python tools/timing_eval.py "$out/listen/input" "$out/listen/timing-$t"
            done
            diff -qr "$out/listen/timing-1" "$out/listen/timing-2"
            execute_trial timing-live python tools/timing_stream.py "$out/listen/input" "$out/listen/timing-live" "$agent_folder" "$out/listen/timing-1/report.json"
            for t in 1 2; do
                execute_trial "edge-$t" python tools/edge_eval.py "$out/listen/input" "$out/listen/edge-$t" "$out/listen/timing-live"
            done
            diff -qr "$out/listen/edge-1" "$out/listen/edge-2"
            for method in compact deflate; do
                for t in 1 2; do
                    tag="pages-$method-$t"
                    execute_trial "$tag" python tools/pages_eval.py "$out/listen/input" "$out/listen/$tag" "$out/listen/timing-live" "$out/chronicle.json" --method "$method"
                done
                diff -qr "$out/listen/pages-$method-1" "$out/listen/pages-$method-2"
            done
            if [[ -d "$out/grounded/dev" ]]; then
                for n in 1 2; do
                    execute_trial "memory-scene-$n" python tools/memory_scene_eval.py "$out/grounded/dev" "$out/listen/pages-compact-$n" "$out/grounded/scene-$n.json" "$out/grounded/memory-scene-$n.json"
                done
                cmp "$out/grounded/memory-scene-1.json" "$out/grounded/memory-scene-2.json"
                if [[ -d "$out/doors/doors-full-1" ]]; then
                    execute_trial detail bash tools/replay_detail.sh "$out/grounded" "$out/listen" "$out/doors/doors-full-1" "$out/detail"
                    if [[ -d "$out/doors/reconfirm" ]]; then
                        execute_trial reconfirm-transfer bash tools/replay_reconfirm_transfer.sh "$out/grounded" "$out/listen" "$out/doors/reconfirm" "$out/reconfirm-transfer"
                    fi
                fi
            fi
            if [[ ${TFCD_EDGE_CLOCK:-} == 1 ]]; then
                for stage in pilot quick full; do
                    execute_trial "edge-clock-$stage" bash tools/edge_clock_run.sh "$out/listen" "$out/listen/edge-clock-$stage" "$stage"
                done
            fi
            for stage in quick adapter; do
                execute_trial "brief-clock-$stage" python tools/brief_clock.py "$out/listen" "$out/listen/brief-clock-$stage" "$stage"
            done
            if [[ ${TFCD_BRIEF_CLOCK:-} == 1 || ${TFCD_SERIAL_CLOCK:-} == 1 || ${TFCD_ONBOARD_CLOCK:-} == 1 ]]; then
                execute_trial brief-clock-pilot python tools/brief_clock.py "$out/listen" "$out/listen/brief-clock-pilot" pilot
            fi
            if [[ ${TFCD_BRIEF_CLOCK:-} == 1 ]]; then
                execute_trial brief-clock-full python tools/brief_clock.py "$out/listen" "$out/listen/brief-clock-full" full
            fi
            if [[ ${TFCD_SERIAL_CLOCK:-} == 1 ]]; then
                execute_trial serial-board bash tools/replay_serial.sh "$out/listen/serial-board"
                for stage in pilot quick full; do
                    ref=quick
                    if [[ $stage == pilot ]]; then ref=pilot; fi
                    execute_trial "serial-clock-$stage" python tools/serial_clock.py "$out/listen" "$out/listen/serial-board/1" "$out/listen/brief-clock-$ref/report.json" "$out/listen/serial-clock-$stage" "$stage"
                done
            fi
            if [[ ${TFCD_ONBOARD_CLOCK:-} == 1 ]]; then
                execute_trial onboard-clock bash tools/onboard_run.sh "$out/listen" full
            fi
        fi
        if [[ ${TFCD_LISTEN_CLOCK:-} == 1 ]]; then
            for stage in pilot first rest; do
                execute_trial "listen-$stage" bash tools/listen_run.sh "$out/listen" "$stage"
            done
        fi
        execute_trial scout-dev python tools/scout_eval.py "${inputs[@]}" "$out/scout-dev" --development
        for n in 1 2; do
            execute_trial "scout-$n" python tools/scout_eval.py "${inputs[@]}" "$out/scout-$n"
        done
        for f in report.json trials.xz; do cmp "$out/scout-1/$f" "$out/scout-2/$f"; done
        for n in 1 2; do
            execute_trial "support-$n" python tools/support_eval.py "$out/scout-dev" "$out/scout-$n" "$out/support-$n"
            execute_trial "attention-$n" python tools/attention_eval.py "$out/scout-dev" "$out/scout-$n" "$out/attention-$n"
            execute_trial "rhythm-$n" python tools/rhythm_eval.py "$out/scout-dev" "$out/scout-$n" "$data/pamap2-uci.zip" "$out/rhythm-$n"
            extra=()
            if [[ "$n" == 1 ]]; then extra+=(--verify); fi
            execute_trial "blend-$n" python tools/blend_eval.py "$out/rhythm-$n" "$out/blend-$n" "${extra[@]}"
            execute_trial "patterns-$n" python tools/pattern_eval.py "$out/rhythm-$n" "$out/patterns-$n" "${extra[@]}"
            execute_trial "pat-review-$n" python tools/pattern_review_eval.py "$out/rhythm-$n" "$out/pat-review-$n" "${extra[@]}"
            execute_trial "glimpse-$n" python tools/glimpse_eval.py "$data/mhealth-uci.zip" "$out/glimpse-$n" --prior "$out/scout-$n/report.json"
        done
        diff -qr "$out/support-1" "$out/support-2"
        diff -qr "$out/attention-1" "$out/attention-2"
        diff -qr "$out/rhythm-1" "$out/rhythm-2"
        diff -qr "$out/blend-1" "$out/blend-2"
        diff -qr "$out/patterns-1" "$out/patterns-2"
        diff -qr "$out/pat-review-1" "$out/pat-review-2"
        diff -qr "$out/glimpse-1" "$out/glimpse-2"
        if [[ "${TFCD_FLOW_CLOCK:-}" == 1 ]]; then
            execute_trial flow-short python tools/flow_trial.py "$data/mhealth-uci.zip" "$out/flow-short" --pilot
            execute_trial flow-long python tools/flow_trial.py "$data/mhealth-uci.zip" "$out/flow-long"
        fi
        if [[ "${TFCD_MOTION_CLOCK:-}" == 1 ]]; then
            execute_trial motion-short python tools/motion_trial.py "$data/mhealth-uci.zip" "$out/motion-short" --pilot
            execute_trial motion-long python tools/motion_trial.py "$data/mhealth-uci.zip" "$out/motion-long"
        fi
    fi
fi
execute_trial probe-pilot python tools/probe_eval.py --pilot --output "$out/probe-pilot.json"
execute_trial probe python tools/probe_eval.py --output "$out/probe.json"
if [[ ${TFCD_CROSSING:-} == 1 ]]; then
    mkdir -p -m 700 "$out/listen"
    execute_trial crossing-1 python tools/crossing_eval.py "$out/listen/crossing-1"
    execute_trial crossing-2 python tools/crossing_eval.py "$out/listen/crossing-2" --reverse
    diff -qr "$out/listen/crossing-1" "$out/listen/crossing-2"
    execute_trial crossing-audit python tools/crossing_eval.py "$out/listen/crossing-1" --audit
fi
core=${TFCD_CORE:-$(python -c 'import os;print(min(os.sched_getaffinity(0)))')}
execute_trial compute python tools/compute_eval.py "$data/har.zip" "$data/motion.zip" "$data/dsads-uci.zip" --core "$core" --output "$out/compute.json"
execute_trial har python tools/har_eval.py "$data/har.zip" "$out"
execute_trial history python tools/history_eval.py "$data/har.zip" "$out/history"
if [[ -n "${TFCD_WAKE_CORES:-}" ]]; then
    read -r -a wake_cores <<< "$TFCD_WAKE_CORES"
    for name in pilot founders har; do
        extra=()
        if [[ "$name" == har ]]; then extra+=(--har "$data/har.zip"); fi
        execute_trial "wake-$name" python tools/wake_trials.py "$name" "$out/wake-$name" --cores "${wake_cores[@]}" "${extra[@]}"
        execute_trial "wake-$name-replay" python tools/wake_eval.py "$out/wake-$name"
    done
fi
execute_trial pocket python tools/pocket_eval.py "$data/motion.zip" "$out"
execute_trial cues python tools/cue_eval.py "$data/har.zip" --output "$out/cues.json"
if [[ -n "${TFCD_CONCURRENT_CORES:-}" ]]; then
    read -r -a cores <<< "$TFCD_CONCURRENT_CORES"
    execute_trial duet-pilot python tools/duet_eval.py "$data/har.zip" --cores "${cores[@]}" --pilot --output "$out/duet-pilot.json"
    execute_trial duet python tools/duet_eval.py "$data/har.zip" --cores "${cores[@]}" --output "$out/duet.json"
fi
execute_trial regions python tools/regions_eval.py "$data/har.zip" "$data/motion.zip" --output "$out/regions"
if [[ -r "$data/wisdm-uci.zip" ]]; then
    execute_trial dormant python tools/dormant_eval.py "$data" --output "$out/dormant"
    execute_trial wrist-clock python tools/wrist_clock_eval.py "$data/wisdm-uci.zip" --prior "$out/dormant/dormant.json" --output "$out/wrist-clock"
    execute_trial dormant-proof python tools/check_dormant.py --study "$out/dormant/dormant.json" --timed "$out/wrist-clock/wrist-clock.json" --output "$out/dormant-formal.json"
    execute_trial wrist-quality python tools/wrist_quality.py "$data/wisdm-uci.zip" --prior "$out/dormant/dormant.json" --output "$out/wrist-quality.json"
    execute_trial lineage python tools/lineage_eval.py "$data" --prior "$out/dormant/dormant.json" --output "$out/lineage"
    execute_trial protected python tools/protected_eval.py "$data" --prior "$out/lineage/lineage.json" --timed "$out/wrist-clock/wrist-clock.json" --output "$out/protected"
    execute_trial revision-proof python tools/check_protected.py --study "$out/protected/protected.json" --archive "$out/protected" --output "$out/protected-formal.json"
fi
execute_trial grounding python tools/grounding_eval.py "$data/dsads-uci.zip" --output "$out/grounding"
execute_trial field python tools/field_eval.py "$data/dsads-uci.zip" --output "$out/field"
execute_trial recall python tools/recall_eval.py "$data/dsads-uci.zip" --output "$out/recall.json"
execute_trial second-look python tools/second_eval.py "$data/dsads-uci.zip" --prior "$out/recall.json" --output "$out/second-look.json"
execute_trial inquiry python tools/inquiry_eval.py "$data/dsads-uci.zip" --prior "$out/second-look.json" --archive "$out/inquiry" --output "$out/inquiry.json"
cmp "$out/field/field.bin" src/tfcd/data/field.bin
execute_trial agreement python tools/agree_eval.py "$data/dsads-uci.zip" --output "$out/agreement.json"
execute_trial stream python tools/stream_eval.py "$data/dsads-uci.zip" "$out/agreement.json" --output "$out/stream.json"
execute_trial response python tools/response_eval.py "$data/dsads-uci.zip" "$out/stream.json" --output "$out/response.json"
execute_trial response-setup python tools/response_eval.py "$data/dsads-uci.zip" "$out/stream.json" --allow-setup --output "$out/response-setup.json"
execute_trial continuous python tools/continuous_eval.py "$data/dsads-uci.zip" --output "$out/continuous.json"
execute_trial watch python tools/watch_eval.py "$data/dsads-uci.zip" --output "$out/watch.json"
execute_trial pulse python tools/pulse_eval.py "$data/dsads-uci.zip" --prior "$out/watch.json" --output "$out/pulse"
execute_trial pulse-repeat python tools/pulse_eval.py "$data/dsads-uci.zip" --prior "$out/watch.json" --output "$out/pulse-repeat"
execute_trial pulse-proof python tools/check_pulse.py --output "$out/pulse-formal.json"
execute_trial delta-proof python tools/check_delta.py --output "$out/delta-formal.json"
execute_trial glimpse-proof python tools/check_glimpse.py --output "$out/glimpse-formal.json"
for n in 1 2; do
    execute_trial "discover-$n" python tools/discover_eval.py "$data/dsads-uci.zip" --archive "$out/discover-$n"
done
cmp "$out/discover-1/discover.json" "$out/discover-2/discover.json"
if [[ -r "$data/pamap2-uci.zip" ]]; then
    for n in 1 2; do
        execute_trial "notices-$n" python tools/notice_eval.py "$out/natural-$n/natural.json" "$out/pam-quality.json" "$out/optional-$n.json" "$out/pulse/pulse.json" "$out/watch.json" --output "$out/notices-$n.json"
        base=("$data/pamap2-uci.zip" --quality "$out/pam-quality.json" --training "$out/natural-$n/natural.json"
              --optional "$out/optional-$n.json" --encoded "$out/delta-$n/delta.json" --notices "$out/notices-$n.json")
        execute_trial "familiar-$n" python tools/familiar_eval.py "${base[@]}" --archive "$out/familiar-$n"
        execute_trial "short-$n" python tools/familiar_eval.py "${base[@]}" --archive "$out/short-$n" --compare-five "$out/familiar-$n/familiar.json"
    done
    cmp "$out/notices-1.json" "$out/notices-2.json"
    cmp "$out/familiar-1/familiar.json" "$out/familiar-2/familiar.json"
    cmp "$out/short-1/familiar.json" "$out/short-2/familiar.json"
fi
execute_trial compare-proof python tools/check_compare.py --output "$out/compare-formal.json"
execute_trial challenge-proof python tools/check_challenge.py --output "$out/challenge-formal.json"
if [[ -r "$data/CascadedTanksFiles.zip" && -r "$data/EMPS.zip" && -r "$data/SilverboxFiles.zip" && -r "$data/WienerHammerBenchMark.mat" ]]; then
    for suffix in '' '-repeat'; do
        execute_trial "compare$suffix" python tools/compare_eval.py "$data" --output "$out/compare$suffix.json"
        execute_trial "challenge$suffix" python tools/challenge_eval.py "$data" --prior "$out/compare$suffix.json" --output "$out/challenge$suffix.json"
        execute_trial "contrast$suffix" python tools/contrast_eval.py "$data" --compare "$out/compare$suffix.json" --challenge "$out/challenge$suffix.json" --output "$out/contrast$suffix.json"
        execute_trial "invent$suffix" python tools/invent_eval.py "$data" --compare "$out/compare$suffix.json" --contrast "$out/contrast$suffix.json" --output "$out/invent$suffix.json"
        execute_trial "revisit$suffix" python tools/revisit_eval.py "$data" --compare "$out/compare$suffix.json" --contrast "$out/contrast$suffix.json" --invent "$out/invent$suffix.json" --output "$out/revisit$suffix.json"
    done
fi
for suffix in '' '-repeat'; do
    execute_trial "live$suffix" python tools/live_eval.py "$data/dsads-uci.zip" --pulse "$out/pulse/pulse.json" --watch "$out/watch.json" --output "$out/live$suffix.json"
done
execute_trial folds python tools/ground_folds.py "$data/dsads-uci.zip" --output "$out/folds.json"
for f in activity.bin pocket.bin replay.bin; do cmp "$out/$f" "src/tfcd/data/$f"; done
for f in words.bin clips.bin; do cmp "$out/grounding/$f" "src/tfcd/data/$f"; done
execute_trial founder python tools/learning_eval.py --output "$out/current-founders.json"
execute_trial arm python tools/arm_study.py --output "$out/arm.json"
for name in memory exploration active routes atlas question; do
    execute_trial "$name" python "tools/${name}_eval.py" --output "$out/$name.json"
done
extra=()
if [[ -n "${TFCD_GGUF:-}" ]]; then extra+=(--gguf "$TFCD_GGUF"); fi
execute_trial lab python tools/lab_eval.py --output "$out/lab.json" "${extra[@]}"
execute_trial phrases python tools/phrases_eval.py --output "$out/phrases.json"
execute_trial interview python tools/interview_eval.py --output "$out/interview.json"
execute_trial interview-first python tools/interview_eval.py --explicit-limit --output "$out/interview-first.json"
if [[ -r "$data/fsdd-v1.0.10.zip" ]]; then
    execute_trial acoustic python tools/acoustic_eval.py "$data/fsdd-v1.0.10.zip" --output "$out/acoustic.json"
    for mode in spoken listen; do
        for suffix in '' '-repeat'; do
            execute_trial "$mode$suffix" python "tools/${mode}_eval.py" "$data/fsdd-v1.0.10.zip" --acoustic "$out/acoustic.json" --interview "$out/interview.json" --output "$out/$mode$suffix.json"
        done
    done
fi
execute_trial strokes python tools/strokes_eval.py "$data/strokes.zip" --output "$out/strokes.json"
execute_trial shape python tools/shape_eval.py "$data/strokes.zip" --output "$out/shape.json"
execute_trial mesh python tools/mesh_eval.py "$data/strokes.zip" --core "$core" --output "$out/mesh.json"
execute_trial mission python tools/mission_eval.py --output "$out/mission"
for n in 1 2; do
    execute_trial "recipes-$n" python tools/recipe_eval.py "$out/recipes-$n"
done
for f in trials.jsonl report.json; do cmp "$out/recipes-1/$f" "$out/recipes-2/$f"; done
execute_trial workshop-proof python tools/check_workshop.py --output "$out/workshop-formal.json"
execute_trial witness-proof python tools/check_witness.py --output "$out/witness-formal.json"
for n in 1 2; do
    execute_trial "course-$n" python tools/course_eval.py "$out/course-$n" "$n"
    execute_trial "witness-$n" python tools/witness_eval.py "$out/witness-$n"
done
for f in questions.jsonl report.json; do cmp "$out/witness-1/$f" "$out/witness-2/$f"; done
execute_trial season-pilot python tools/season_run.py "$out/season-pilot" --pilot
execute_trial season-pilot-audit python tools/season_eval.py "$out/season-pilot"
execute_trial season-raw-pilot python tools/season_raw.py "$out/season-raw-pilot" --pilot
execute_trial season-raw-pilot-audit python tools/season_raw.py "$out/season-raw-pilot" --evaluate --pilot
if [[ "${TFCD_SEASON_FULL:-}" == 1 ]]; then
    execute_trial season python tools/season_run.py "$out/season"
    execute_trial season-audit python tools/season_eval.py "$out/season"
    execute_trial season-raw python tools/season_raw.py "$out/season-raw"
    execute_trial season-raw-audit python tools/season_raw.py "$out/season-raw" --evaluate
fi
if command -v node >/dev/null; then
    for n in 1 2; do
        execute_trial "gestures-$n" python tools/gesture_eval.py "$out/gestures-$n"
        execute_trial "return-$n" python tools/retrace_eval.py "$out/gestures-$n" "$out/return-$n"
    done
    cmp "$out/gestures-1/frames.json" "$out/gestures-2/frames.json"
    cmp "$out/return-1/report.json" "$out/return-2/report.json"
    if [[ -r "$data/davis480.zip" ]]; then
        for split in train val; do
            for n in 1 2; do
                execute_trial "vision-$split-$n" env "PYTHONPATH=${TFCD_PILLOW:-$PWD/src}:$PYTHONPATH" python tools/vision_eval.py "$data/davis480.zip" "$split" "$out/vision-$split-$n"
            done
            cmp "$out/vision-$split-1/trace.json" "$out/vision-$split-2/trace.json"
            cmp "$out/vision-$split-1/report.json" "$out/vision-$split-2/report.json"
        done
    fi
else
    printf '%s\n' "Node.js unavailable. Skipped visual trajectory and tracking replay." >&2
fi
if [[ -n "${TFCD_GUEST_KERNEL:-}" ]]; then
    execute_trial recovery python tools/fault_eval.py "$TFCD_GUEST_KERNEL" --output "$out/recovery.json"
    execute_trial long python tools/long_eval.py "$TFCD_GUEST_KERNEL" --output "$out/long.json"
fi
(
    cd "$out"
    find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >SHA256SUMS
    sha256sum -c --quiet SHA256SUMS
)
printf 'Experiments finished in %d s. Software only. Results at %s\n' "$((SECONDS-t0))" "$out"
