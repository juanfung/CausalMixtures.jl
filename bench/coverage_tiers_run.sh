#!/bin/sh
# bench/coverage_tiers_run.sh -- coverage tiers 2-4 and 1b (docs/briefs/coverage_tiers_brief.md):
# the README's fit (bench/coverage.jl defaults=true prior=hier move=all hold=auto), 4 chains,
# M = 12000, thin 6 (draws=2000), n_g0 = 5, n = 2000, on K single-threaded processes.
#
#   R2=60 R4=60 nohup caffeinate -ims sh bench/coverage_tiers_run.sh t2 t3 t4 t1b > bench/logs/cov_tiers_launcher.log 2>&1 &
#   pilot: REPS=2 OUT=bench/cov_pilotT.csv sh bench/coverage_tiers_run.sh t2 t3 t4 t1b
#
# Tiers (arguments, any subset, in this order of the task list):
#   t2   :skewed, :roy x r2 {0.5, 0.95}, iv 1, diagnostic       R2 reps (required)  bench/cov_t2_misspec.csv
#   t3   :gaussian, :mixture, r2 0.7, iv 1, realistic mode      R3 reps (50)        bench/cov_t3_realistic.csv
#   t4   :weak_iv with iv = 0.2, and :gaussian with iv = 0.1,  R4 reps (required)  bench/cov_t4_weakiv.csv
#        x r2 {0.5, 0.95}, diagnostic (two harness calls)
#   t1b  :mixture, r2 0.95, iv 1, diagnostic (tier 1's seeds)   R1B reps (100)      bench/cov_t1b_mixture.csv
# REPS sets every tier's reps; OUT sends every tier to one file set (the pilot). K (8) processes.
# EXTRA (testing only) is appended to every harness call, e.g. EXTRA="M=1800 n=300" for a smoke run.
# Each process runs the harness calls one after another; the calls' tasks are dealt out round robin
# as one list (bench/coverage.jl offset=, the number of tasks of the earlier calls), so the shards
# get about the same number of tasks. Process i writes <out>.shard<i>.csv and
# bench/logs/cov_tiers_shard<i>.log.
#
# Refuses to start with modified tracked files (so the CSVs come from a committed harness; untracked
# files, such as the CSVs of an earlier launch, are allowed), and while another launch holds the
# lock bench/logs/cov_tiers.lock (removed on exit; after a hard kill of the launcher, remove it by
# hand once no coverage.jl is running). Resumable: rerun the same command with the same K and reps
# (finished (cell, rep) pairs are skipped; a shard file's partial lines are repaired by
# bench/coverage.jl). Each launch writes a marker into every shard log; at the end the FAILED lines,
# the crashed harness calls (non-zero exit) and the warnings (all, and the effects burn-in ones)
# after the marker are counted, and a summary is written per out file: <out base>_summary.md.
cd "$(dirname "$0")/.." || exit 1
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "tracked files are modified (git status --porcelain --untracked-files=no); commit first" >&2
    exit 1
fi
[ "$#" -ge 1 ] || { echo "usage: sh bench/coverage_tiers_run.sh t2 t3 t4 t1b (any subset)" >&2; exit 1; }
mkdir -p bench/logs
LOCK=bench/logs/cov_tiers.lock
mkdir "$LOCK" 2>/dev/null || { echo "another launch holds $LOCK; stopping" >&2; exit 1; }
trap 'rmdir "$LOCK"' EXIT
trap 'exit 1' INT TERM HUP
K=${K:-8}
R3=${R3:-50}
R1B=${R1B:-100}
if [ -n "$REPS" ]; then R2=$REPS; R3=$REPS; R4=$REPS; R1B=$REPS; fi
COMMON="n=2000 prior=hier move=all hold=auto defaults=true chains=4 M=12000 draws=2000 n_g0=5"
STAMP="=== launch $(date '+%F %T') pid $$ ==="

## the job list: one line per harness call, "tasks|out|args"
JOBS=""
for t in "$@"; do
    case $t in
        t2) [ -n "$R2" ] || { echo "set R2 (reps per tier 2 cell)" >&2; exit 1; }
            JOBS="$JOBS$((4 * R2))|${OUT:-bench/cov_t2_misspec.csv}|scenario=skewed,roy r2=0.5,0.95 iv=1 diagnostic=true reps=$R2
" ;;
        t3) JOBS="$JOBS$((2 * R3))|${OUT:-bench/cov_t3_realistic.csv}|scenario=gaussian,mixture r2=0.7 iv=1 diagnostic=false reps=$R3
" ;;
        t4) [ -n "$R4" ] || { echo "set R4 (reps per tier 4 cell)" >&2; exit 1; }
            JOBS="$JOBS$((2 * R4))|${OUT:-bench/cov_t4_weakiv.csv}|scenario=weak_iv r2=0.5,0.95 iv=0.2 diagnostic=true reps=$R4
$((2 * R4))|${OUT:-bench/cov_t4_weakiv.csv}|scenario=gaussian r2=0.5,0.95 iv=0.1 diagnostic=true reps=$R4
" ;;
        t1b) JOBS="$JOBS$R1B|${OUT:-bench/cov_t1b_mixture.csv}|scenario=mixture r2=0.95 iv=1 diagnostic=true reps=$R1B
" ;;
        *) echo "unknown tier $t (t2, t3, t4 or t1b)" >&2; exit 1 ;;
    esac
done
printf '%s' "$JOBS" > bench/logs/cov_tiers_jobs.txt
echo "$(date '+%F %T') start, K = $K, tiers: $*"
cat bench/logs/cov_tiers_jobs.txt

i=1
while [ "$i" -le "$K" ]; do
    LOG=bench/logs/cov_tiers_shard$i.log
    echo "$STAMP" >> $LOG
    (
        OFF=0
        while IFS='|' read -r NT O ARGS; do
            [ -n "$NT" ] || continue
            OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/coverage.jl $COMMON $ARGS $EXTRA out=$O shard=$i/$K offset=$OFF < /dev/null >> $LOG 2>&1 ||
                echo "CRASHED: harness call exited non-zero: $ARGS out=$O shard=$i/$K offset=$OFF" >> $LOG
            OFF=$((OFF + NT))
        done < bench/logs/cov_tiers_jobs.txt
    ) &
    i=$((i + 1))
done
wait

## FAILED, CRASHED and Warning lines after this launch's marker, over all shard logs
count() {
    c=0
    i=1
    while [ "$i" -le "$K" ]; do
        n=$(awk -v s="$STAMP" -v pat="$1" '$0 == s {c = 0; on = 1; next} on && $0 ~ pat {c++} END {print c + 0}' bench/logs/cov_tiers_shard$i.log)
        c=$((c + n))
        i=$((i + 1))
    done
    echo $c
}
NF=$(count '^FAILED')
NC=$(count '^CRASHED')
NW=$(count 'Warning')
NE=$(count 'Warning: effects')
echo "$(date '+%F %T') done; $NF failed tasks, $NC crashed harness calls, $NE effects burn-in warnings, $NW warnings in all (e.g. the separated-units warning) in this launch (bench/logs/cov_tiers_shard*.log)"
for O in $(cut -d'|' -f2 bench/logs/cov_tiers_jobs.txt | sort -u); do
    S="${O%.csv}_summary.md"
    julia --project=. bench/coverage_summary.jl $O > $S 2>> bench/logs/cov_tiers_summary.err &&
        echo "$(date '+%F %T') summary $S" || echo "$(date '+%F %T') summary of $O FAILED (bench/logs/cov_tiers_summary.err)"
done
touch bench/logs/cov_tiers.done
