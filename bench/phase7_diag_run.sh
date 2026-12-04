#!/bin/sh
# bench/phase7_diag_run.sh -- Phase 7 stage 1, the diagnosis (docs/briefs/phase7_brief.md section 2):
#   (0) selftest (the replay machinery; stop on failure);
#   (1) D1 (188 chains) and the bit-for-bit gate against 6d's chain means (stop on failure);
#   (2) D2, D5 and D6 in one sharded pass (D2 and D5 read D1's end states and traces);
#   (3) the summary, which writes bench/logs/phase7_diag/D3_reps.txt when its D3 trigger fires
#       (>= 3 entries into T after sweep 1000, each lasting >= 500 sweeps); then D3, and the summary again.
# K single-threaded processes. Resumable: rerun the same command (finished tasks are skipped).
#   nohup caffeinate -ims sh bench/phase7_diag_run.sh > bench/logs/phase7_diag_launcher.log 2>&1 &
# Outputs: bench/phase7_diag_<EXP>.shard<i>.csv (rows), bench/phase7_diag_summary.md, and the traces,
# labels and states under bench/logs/phase7_diag/ (not committed).
# Review fixes (2026-12-04): the D1 stage is skipped when the gate already passes (all 188 rows,
# bit for bit); both summary calls stop the launcher on a non-zero exit.
cd "$(dirname "$0")/.." || exit 1
K=${K:-8}
TD=bench/logs/phase7_diag
mkdir -p "$TD"
if [ -f "$TD/STOP" ]; then
    echo "$(date '+%F %T') $TD/STOP exists (a D1 chain was not bit for bit): investigate, then remove it"
    exit 1
fi

run_stage() {
    i=1
    while [ "$i" -le "$K" ]; do
        OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase7_diag.jl exp="$1" shard=$i/$K \
            >> bench/logs/phase7_diag_$1_shard$i.log 2>&1 &
        i=$((i + 1))
    done
    wait
}

echo "$(date '+%F %T') selftest"
if ! OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase7_diag.jl exp=selftest > bench/logs/phase7_diag_selftest.log 2>&1; then
    echo "$(date '+%F %T') SELFTEST FAILED: see bench/logs/phase7_diag_selftest.log; stopping"
    exit 1
fi

## review fix (2026-12-04): D1 is a no-op when every D1 row exists and matches 6d (the gate passes);
## otherwise the resumable D1 stage runs the missing chains. The gate runs again after it.
if julia --project=. bench/phase7_diag.jl exp=gate > /dev/null 2>&1; then
    echo "$(date '+%F %T') all D1 chains present and bit for bit: D1 stage skipped"
else
    echo "$(date '+%F %T') D1, K = $K"
    run_stage D1
fi
if ! julia --project=. bench/phase7_diag.jl exp=gate > bench/phase7_diag_gate.txt 2>&1; then
    echo "$(date '+%F %T') GATE FAILED (D1 not bit for bit with 6d, or chains missing): see bench/phase7_diag_gate.txt; stopping"
    touch bench/logs/phase7_diag.failed
    exit 1
fi
echo "$(date '+%F %T') gate passed; D2, D5, D6"
run_stage stage2

echo "$(date '+%F %T') summary (D3 trigger)"
## review fix (2026-12-04): a summary crash must not read as "D3 trigger did not fire"
julia --project=. bench/phase7_diag_summary.jl > bench/logs/phase7_diag_summary.log 2>&1 ||
    { echo "$(date '+%F %T') SUMMARY FAILED: see bench/logs/phase7_diag_summary.log; stopping"; exit 1; }
if [ -f "$TD/D3_reps.txt" ]; then
    echo "$(date '+%F %T') D3 trigger fired: D3 on $(wc -l < "$TD/D3_reps.txt") reps"
    run_stage D3
    julia --project=. bench/phase7_diag_summary.jl > bench/logs/phase7_diag_summary.log 2>&1 ||
        { echo "$(date '+%F %T') SUMMARY FAILED (after D3): see bench/logs/phase7_diag_summary.log; stopping"; exit 1; }
else
    echo "$(date '+%F %T') D3 trigger did not fire"
fi
NF=$(cat bench/logs/phase7_diag_*_shard*.log | grep -c FAILED)
touch bench/logs/phase7_diag.done
echo "$(date '+%F %T') done; $NF failed tasks (FAILED lines in bench/logs/phase7_diag_*_shard*.log); summary in bench/phase7_diag_summary.md"
