#!/bin/sh
# bench/pop_target_run.sh -- the confirming run of the population target of effects()
# (docs/briefs/population_target_brief.md, "Confirming run"): bench/coverage.jl targets=both on
# :roy, :skewed and :gaussian, r2 0.95, iv 1, diagnostic, n = 2000, with the README's fit
# (defaults=true prior=hier move=all hold=auto), 4 chains, M = 12000, thin 6 (draws=2000), n_g0 = 5,
# and new data (seed=20261223).
#
#   mkdir -p bench/logs
#   nohup caffeinate -ims sh bench/pop_target_run.sh > bench/logs/pop_target_launcher.log 2>&1 &
#   smoke: K=4 REPS=2 OUT=bench/smoke_pop_target.csv EXTRA="n=300 M=1800" sh bench/pop_target_run.sh
#
# REPS (60) replications per cell; K (8) processes; OUT (bench/pop_target.csv) the file set; EXTRA
# (testing only) is appended to the harness call and overrides its keys. File sets match by prefix,
# so the name of a smoke run must not start with pop_target. Process i writes <out>.shard<i>.csv and
# bench/logs/<out name>_shard<i>.log.
#
# Refuses to start with modified tracked files (so the CSVs come from a committed harness; untracked
# files, such as the CSVs of an earlier launch, are allowed), and while another launch holds the
# lock bench/logs/pop_target.lock. The lock is removed at the end of a launch. It stays when the
# launcher is stopped or killed, because its coverage.jl processes may keep running: stop them or let
# them finish, then remove it by hand. Resumable: rerun the same command with the same K and REPS
# (finished (cell, rep) pairs are skipped; bench/coverage.jl repairs a shard file's partial lines).
# Each launch writes a marker into every shard log. At the end the FAILED lines, the crashed harness
# calls (non-zero exit) and the warnings (all, and the effects burn-in ones) after the marker are
# counted, and bench/pop_target_summary.jl writes <out base>_summary.md.
cd "$(dirname "$0")/.." || exit 1
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "tracked files are modified (git status --porcelain --untracked-files=no); commit first" >&2
    exit 1
fi
mkdir -p bench/logs
LOCK=bench/logs/pop_target.lock
mkdir "$LOCK" 2>/dev/null || { echo "another launch holds $LOCK; stopping" >&2; exit 1; }
trap 'rmdir "$LOCK"' EXIT
trap 'trap - EXIT; echo "launcher stopped; its coverage.jl processes may still run, so $LOCK stays" >&2; exit 1' INT TERM HUP
K=${K:-8}
REPS=${REPS:-60}
OUT=${OUT:-bench/pop_target.csv}
NAME=$(basename "$OUT" .csv)
ARGS="scenario=roy,skewed,gaussian n=2000 r2=0.95 iv=1 diagnostic=true prior=hier move=all hold=auto defaults=true"
ARGS="$ARGS chains=4 M=12000 draws=2000 n_g0=5 targets=both seed=20261223 reps=$REPS"
STAMP="=== launch $(date '+%F %T') pid $$ ==="
echo "$(date '+%F %T') start, $(julia --version), commit $(git rev-parse --short HEAD), K = $K"
echo "$ARGS $EXTRA out=$OUT"

i=1
while [ "$i" -le "$K" ]; do
    LOG=bench/logs/${NAME}_shard$i.log
    echo "$STAMP" >> "$LOG"
    (
        OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/coverage.jl $ARGS $EXTRA out=$OUT shard=$i/$K < /dev/null >> "$LOG" 2>&1 ||
            echo "CRASHED: harness call exited non-zero: shard=$i/$K" >> "$LOG"
    ) &
    i=$((i + 1))
done
wait

## FAILED, CRASHED and Warning lines after this launch's marker, over all shard logs
count() {
    c=0
    i=1
    while [ "$i" -le "$K" ]; do
        n=$(awk -v s="$STAMP" -v pat="$1" '$0 == s {c = 0; on = 1; next} on && $0 ~ pat {c++} END {print c + 0}' "bench/logs/${NAME}_shard$i.log")
        c=$((c + n))
        i=$((i + 1))
    done
    echo $c
}
NF=$(count '^FAILED')
NC=$(count '^CRASHED')
NW=$(count 'Warning')
NE=$(count 'Warning: effects')
echo "$(date '+%F %T') done; $NF failed tasks, $NC crashed harness calls, $NE effects burn-in warnings, $NW warnings in all (e.g. the separated-units warning) in this launch (bench/logs/${NAME}_shard*.log)"
S="${OUT%.csv}_summary.md"
julia --project=. bench/pop_target_summary.jl "$OUT" reps=$REPS > "$S" 2> "bench/logs/${NAME}_summary.err" &&
    echo "$(date '+%F %T') summary $S" || echo "$(date '+%F %T') summary of $OUT FAILED (bench/logs/${NAME}_summary.err)"
touch "bench/logs/${NAME}.done"
