#!/bin/sh
# bench/phase7_confirm_run.sh -- Phase 7 confirmation run (docs/briefs/phase7_f6_brief.md): (1) the
# arm-D check tasks (reps 1-3 of every cell, through the F harness with burnin_hold = 0), which must
# reproduce 6d's arm-D rows bit for bit (bench/phase7_confirm_check.jl), else stop; (2) the main run
# (arm F on all six cells, arm L on the two mixture n = 2000 cells); (3) the summary. K
# single-threaded processes. Resumable: rerun the same command (a check that already passed is
# re-verified from its rows, and finished tasks are skipped).
#   nohup caffeinate -ims sh bench/phase7_confirm_run.sh > bench/logs/phase7_confirm_launcher.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
mkdir -p bench/logs
K=${K:-8}
echo "$(date '+%F %T') start check, K = $K"
i=1
while [ "$i" -le "$K" ]; do
    OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase7_confirm.jl phase=check shard=$i/$K \
        >> bench/logs/phase7_confirm_check_shard$i.log 2>&1 &
    i=$((i + 1))
done
wait
if ! julia --project=. bench/phase7_confirm_check.jl bench/phase7_confirm_check.csv > bench/phase7_confirm_check_output.txt 2>&1; then
    echo "$(date '+%F %T') CHECK FAILED: see bench/phase7_confirm_check_output.txt; stopping"
    touch bench/logs/phase7_confirm.failed
    exit 1
fi
echo "$(date '+%F %T') check passed; start main"
i=1
while [ "$i" -le "$K" ]; do
    OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase7_confirm.jl phase=main shard=$i/$K \
        >> bench/logs/phase7_confirm_shard$i.log 2>&1 &
    i=$((i + 1))
done
wait
NF=$(cat bench/logs/phase7_confirm_shard*.log | grep -c FAILED)
echo "$(date '+%F %T') main done; $NF failed tasks (see FAILED lines in bench/logs/phase7_confirm_shard*.log)"
julia --project=. bench/phase7_confirm_summary.jl > bench/phase7_confirm_summary.md 2> bench/logs/phase7_confirm_summary.err
SE=$?
echo "$(date '+%F %T') summary written to bench/phase7_confirm_summary.md (exit $SE)"
touch bench/logs/phase7_confirm.done
