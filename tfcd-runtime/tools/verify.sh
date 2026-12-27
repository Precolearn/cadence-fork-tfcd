#!/usr/bin/env bash
# Offline after environment setup. All output calculations are fresh. Never operates real hardware.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/native/target}"
start=$SECONDS
bash tools/check.sh tests examples
if command -v node >/dev/null; then
    node --check src/tfcd/lab_ui/listen.js
    node --experimental-default-type=module --check src/tfcd/lab_ui/vision.js
    node --check src/tfcd/lab_ui/workshop.js
    node --check src/tfcd/lab_ui/motion.js
    node --check src/tfcd/lab_ui/day.js
    node --check src/tfcd/lab_ui/signals.js
    node --check src/tfcd/lab_ui/roam.js
    node --check src/tfcd/lab_ui/life.js
    node --check src/tfcd/lab_ui/utter.js
    node --check src/tfcd/lab_ui/relay.js
    node --check src/tfcd/lab_ui/joint.js
    node --check src/tfcd/lab_ui/home.js
    node --check src/tfcd/lab_ui/scene.js
    node --experimental-default-type=module tools/check_tracker.mjs
else
    printf '%s\n' "Node.js unavailable. Skipped JS camera mocks and tracker parity." >&2
fi
rust=tools/rta/Cargo.toml
cargo fmt --manifest-path "$rust" --check
cargo clippy --manifest-path "$rust" --locked --offline --release --all-targets -- -D warnings
cargo test --manifest-path "$rust" --locked --offline --release
scratch=$(mktemp -d)
trap 'rm -f -- "$scratch/drift.json" && rmdir -- "$scratch"' EXIT
python tools/check_drift.py --output "$scratch/drift.json"
python tools/check_mesh.py
python tools/check_dormant.py
python tools/check_protected.py
python tools/check_pulse.py
python tools/check_delta.py
python tools/check_glimpse.py
python tools/check_order.py
python tools/check_blend.py
python tools/check_analogy.py
python tools/check_cutoff.py
python tools/check_intake.py
python tools/check_chronicle.py
python tools/check_selective.py
python tools/check_joint.py
python tools/check_circuit.py
python tools/check_crossing.py
python tools/check_agent.py
python tools/check_duration.py
python tools/check_decimal.py
python tools/check_pacing.py
python tools/check_edge.py
python tools/check_brief.py
python tools/check_pages.py
python tools/check_successor.py
python tools/check_reconfirm.py
python tools/check_reassess.py
python tools/check_authority.py
python tools/check_probe_bound.py
python tools/check_attribution_bound.py
python tools/check_vote_origin_bound.py
python tools/check_verdict_bound.py
python tools/check_borrow_bound.py
python tools/check_query_veto.py
python tools/check_credit_bound.py
python tools/check_borrow_credit_bound.py
python tools/check_identity_cost_bound.py
python tools/check_frozen_alarm_bound.py
python tools/check_tree_alarm_bound.py
python tools/check_path_failure_bound.py
python tools/check_pair_support_bound.py
python tools/check_recovery_hold_bound.py
python tools/check_after_action_bound.py
python tools/check_deferred_check_bound.py
python tools/check_paired_receipt_bound.py
python tools/check_owner_balance_bound.py
python tools/check_realized_reserve_bound.py
python tools/check_reserve_model_bound.py
python tools/check_personal_limit_bound.py
python tools/check_weight_action_bound.py
python tools/check_veto_memory_bound.py
python tools/check_winner_runs_bound.py
python tools/check_default_value_bound.py
python tools/check_split_alarm_bound.py
python tools/check_frozen_context_bound.py
python tools/check_finite_risk_bound.py
python tools/check_file_order_bound.py
python tools/check_dispute_delay_bound.py
python tools/check_label_count_bound.py
python tools/check_last_vote_bound.py
python tools/check_entry_signal_bound.py
python tools/check_issued_outcome_bound.py
python tools/check_outcome_range_bound.py
python tools/check_shadow_receipt_bound.py
python tools/check_change_scope_bound.py
python tools/check_probe_timing_bound.py
python tools/check_ballot_budget_bound.py
python tools/check_truth_cost_bound.py
python tools/check_lagged_probe_bound.py
python tools/check_candidate_limit_bound.py
python tools/check_seed_receipt_bound.py
python tools/check_first_risk_bound.py
python tools/check_false_return_bound.py
python tools/check_pivotal_return_bound.py
python tools/check_matched_order_bound.py
python tools/check_capped_receipt_bound.py
python tools/check_settlement_order_bound.py
python tools/check_early_settlement_bound.py
python tools/check_fast_receipt_bound.py
python tools/check_live_context_bound.py
python tools/check_person_match_bound.py
python tools/check_owed_check_bound.py
python tools/check_anchor_return_bound.py
python tools/check_cohort_alarm_bound.py
python tools/check_scope_window_bound.py
python tools/check_route_balance_bound.py
python tools/check_recent_scope_bound.py
python tools/check_reference_size_bound.py
python tools/check_issued_history_bound.py
python tools/check_double_receipt_bound.py
python tools/check_local_sign_bound.py
python tools/check_live_proposal_bound.py
python tools/check_proposal_effect_bound.py
python tools/check_equal_origin_bound.py
python tools/check_start_timing_bound.py
python tools/check_old_direction_bound.py
python tools/check_impulse_limit_bound.py
python tools/check_dual_floor_bound.py
python tools/check_cascade_order_bound.py
python tools/check_shifted_delay_bound.py
python tools/check_quiet_history_bound.py
python tools/check_balanced_origin_bound.py
python tools/check_bank_count_bound.py
python tools/check_bank_delay_bound.py
python tools/check_rotating_source_bound.py
python tools/check_margin_grid_bound.py
python tools/check_advice_timing_bound.py
python tools/check_margin_witness_bound.py
python tools/check_label_orbit_bound.py
python tools/check_conflict_roles_bound.py
python tools/check_switch_range_bound.py
python tools/check_switch_confirm_bound.py
python tools/check_switch_outage_bound.py
python tools/check_write_reasons_bound.py
python tools/check_negative_table_bound.py
python tools/check_negative_split_bound.py
python tools/check_shared_alert_bound.py
python tools/check_policy_check_bound.py
python tools/check_cut_elimination_bound.py
python tools/check_cut_followup_bound.py
python tools/check_alert_clock_bound.py
python tools/check_cut_held_bound.py
python tools/check_cut_stress_bound.py
python tools/check_entry_swap_bound.py
python tools/check_disagreement_route_bound.py
python tools/check_intent_timing_bound.py
python tools/check_zero_point_bound.py
python tools/check_intent_quota_bound.py
python tools/check_triad_route_bound.py
python tools/check_resolve_split_bound.py
python tools/check_closed_alert_bound.py
python tools/check_support_table_bound.py
python tools/check_mode_site_bound.py
python tools/check_vote_state_bound.py
python tools/check_search_reward_bound.py
python tools/check_fork_forecast_bound.py
python tools/check_ticket_cap_bound.py
python tools/check_reserved_rounds_bound.py
python tools/check_probe_wait_bound.py
python tools/check_learned_correction_bound.py
python tools/check_person_chain_bound.py
python tools/check_paired_shift_bound.py
python tools/check_reported_pass_bound.py
python tools/check_core_ablation_bound.py
python tools/check_clock_transfer_bound.py
python tools/check_read_support.py
python tools/check_local_selection.py
python tools/check_window_ceiling.py
python tools/check_detector_channel.py
python tools/check_detector_costs.py
python tools/check_interference.py
bash tools/run_footprint.sh
python examples/try_agent.py
python examples/try_edge.py
python examples/try_brief.py
python examples/try_onboard.py
python examples/try_classroom.py
python examples/try_journey.py
python examples/try_review.py
python examples/try_reassess.py
python tools/check_spotcheck.py
python tools/check_phrase.py
python tools/check_recollection.py
python tools/check_compare.py
python tools/check_challenge.py
python tools/check_age.py
python tools/check_workshop.py
python tools/check_witness.py
if [[ -n "$(gcc -print-file-name=libasan.so)" && -f "$(gcc -print-file-name=libasan.so)" ]]; then
    bash tools/check_pulse.sh
    bash tools/check_delta.sh
    bash tools/check_age.sh
    bash tools/check_glimpse.sh
fi
python - "$scratch/drift.json" <<'PY'
import json,sys
from pathlib import Path
fresh=json.loads(Path(sys.argv[1]).read_bytes())
old=json.loads(Path("research/evidence/drift.json").read_bytes())
for k in ("source_sha256","checked_sha256","founders_sha256","founders","axioms","exact_equalities_and_inequalities"):
    if fresh[k]!=old[k]:
        raise ValueError("Lean evidence changed: "+k)
PY
python tools/recheck.py "$@"
printf 'Offline regression finished in %s seconds. Physical approval is a separate measurement.\n' "$((SECONDS-start))"
