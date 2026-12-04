#!/bin/sh
# bench/phase6e_z03_run.sh -- Phase 6e part A (docs/briefs/phase6e_brief.md): the z03 multi-seed
# check, K single-threaded processes, then the summary. Resumable: rerun the same command.
#   nohup caffeinate -ims sh bench/phase6e_z03_run.sh > bench/logs/phase6e_z03_launcher.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
mkdir -p bench/logs
K=${K:-8}
echo "$(date '+%F %T') start, K = $K"
i=1
while [ "$i" -le "$K" ]; do
    OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase6e_z03.jl shard=$i/$K \
        > bench/logs/phase6e_z03_shard$i.log 2>&1 &   # per launch: FAILED counts this launch only
    i=$((i + 1))
done
wait
NF=$(cat bench/logs/phase6e_z03_shard*.log | grep -c FAILED)
julia --project=. bench/phase6e_z03_summary.jl > bench/phase6e_z03_summary.md 2>&1
touch bench/logs/phase6e_z03.done
echo "$(date '+%F %T') done; $NF failed tasks; summary in bench/phase6e_z03_summary.md"
