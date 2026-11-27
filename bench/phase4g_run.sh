#!/bin/sh
# bench/phase4g_run.sh -- Phase 4g stage 2: the collapsed move's mixing study.
# (A) bench/phase4g_mixing.jl: mixture and gaussian, n = 2000, r2 = 0.95, diagnostic, iv = 1,
#     20 reps, collapsed_move :none vs :outcome, 4 chains x 6000, common random numbers; K
#     single-threaded processes (shard=i/K). Resumable: rerun the same command with the same K.
# (B) bench/phase4g_smoke.jl with 16 chains on generate_hedonic_data(500, 1234) (base) and its
#     weak-instrument variant (z03): :none / :outcome / :all. Runs after (A).
#
#   nohup caffeinate -ims sh bench/phase4g_run.sh > bench/logs/phase4g_launcher.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
mkdir -p bench/logs
K=${K:-8}
REPS=${REPS:-20}
OUT=${OUT:-bench/phase4g_mixing.csv}
BASE=${OUT%.csv}
NAME=$(basename "$BASE")
echo "$(date '+%F %T') start (A) $NAME: REPS = $REPS, K = $K"
i=1
while [ "$i" -le "$K" ]; do
    OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase4g_mixing.jl reps=$REPS out=$OUT shard=$i/$K \
        >> bench/logs/${NAME}_shard$i.log 2>&1 &
    i=$((i + 1))
done
wait
julia --project=. bench/phase4g_mixing_summary.jl $OUT > ${BASE}_summary.md
echo "$(date '+%F %T') done (A); start (B)"
for D in base z03; do
    OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase4g_smoke.jl 16 6000 2000 $D \
        > bench/phase4g_hedonic_$D.md 2> bench/logs/phase4g_hedonic_$D.log &
done
wait
touch bench/logs/$NAME.done
echo "$(date '+%F %T') done $NAME"
