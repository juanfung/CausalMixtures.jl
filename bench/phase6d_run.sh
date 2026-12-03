#!/bin/sh
# bench/phase6d_run.sh -- Phase 6d (docs/briefs/phase6d_brief.md): (1) arm C check tasks (reps 1-3 of
# every cell), which must reproduce tier 1 bit for bit (bench/phase6d_check.jl), else stop; (2) the
# main run. K single-threaded processes. Resumable: rerun the same command.
#   nohup caffeinate -ims sh bench/phase6d_run.sh > bench/logs/phase6d_launcher.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
mkdir -p bench/logs
K=${K:-8}
echo "$(date '+%F %T') start check, K = $K"
i=1
while [ "$i" -le "$K" ]; do
    OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase6d.jl phase=check shard=$i/$K \
        >> bench/logs/phase6d_check_shard$i.log 2>&1 &
    i=$((i + 1))
done
wait
if ! julia --project=. bench/phase6d_check.jl bench/phase6d_check.csv > bench/phase6d_check_output.txt 2>&1; then
    echo "$(date '+%F %T') CHECK FAILED: see bench/phase6d_check_output.txt; stopping"
    touch bench/logs/phase6d.failed
    exit 1
fi
echo "$(date '+%F %T') check passed; start main"
i=1
while [ "$i" -le "$K" ]; do
    OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase6d.jl phase=main shard=$i/$K \
        >> bench/logs/phase6d_shard$i.log 2>&1 &
    i=$((i + 1))
done
wait
NF=$(cat bench/logs/phase6d_shard*.log | grep -c FAILED)
touch bench/logs/phase6d.done
echo "$(date '+%F %T') done; $NF failed tasks (see FAILED lines in bench/logs/phase6d_shard*.log)"
