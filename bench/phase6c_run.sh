#!/bin/sh
# bench/phase6c_run.sh -- Phase 6c: diagnose the mixture PATT under-coverage at n = 500
# (docs/briefs/phase6c_brief.md). simulate_selection(500; scenario = :mixture, diagnostic = true,
# iv = 1), r2 in {0.5, 0.95}, arms H, N, HW, NW (bench/phase6c.jl), REPS reps per (r2, arm), common
# random numbers across arms: 2 x REPS x 4 tasks over K single-threaded processes (shard=i/K).
#
# Resumable: rerun the same command. Every finished (r2, rep, arm) is already in OUT's base CSV or
# its shards and is skipped; keep K unchanged so the shards split the rest as before.
#
#   full run (50 reps, 400 tasks):  nohup caffeinate -ims sh bench/phase6c_run.sh > bench/logs/phase6c_launcher.log 2>&1 &
#   pilot (2 reps, 16 tasks):       REPS=2 OUT=bench/phase6c_pilot.csv sh bench/phase6c_run.sh
#
# Writes <OUT base>_summary.md (bench/phase6c_summary.jl) and touches bench/logs/<OUT base name>.done.
cd "$(dirname "$0")/.." || exit 1
mkdir -p bench/logs
K=${K:-8}
REPS=${REPS:-50}
OUT=${OUT:-bench/phase6c.csv}
BASE=${OUT%.csv}
NAME=$(basename "$BASE")
R2=${R2:-0.5,0.95}
ARMS=${ARMS:-H,N,HW,NW}
N=${N:-500}
COMMON="r2=$R2 arms=$ARMS reps=$REPS n=$N chains=4 M=6000 draws=2000 ldraws=200 n_g0=5 seed=20261127"
echo "$(date '+%F %T') start $NAME: R2 = $R2, ARMS = $ARMS, N = $N, REPS = $REPS, K = $K"
i=1
while [ "$i" -le "$K" ]; do
    OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase6c.jl $COMMON out=$OUT shard=$i/$K \
        >> bench/logs/${NAME}_shard$i.log 2>&1 &
    i=$((i + 1))
done
wait
julia --project=. bench/phase6c_summary.jl $OUT > ${BASE}_summary.md
touch bench/logs/$NAME.done
echo "$(date '+%F %T') done $NAME"
