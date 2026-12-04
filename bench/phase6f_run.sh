#!/bin/sh
# bench/phase6f_run.sh -- Phase 6f (docs/briefs/phase6f_brief.md): four gaussian-model families with
# bench/phase6e_z03.jl (K shards each, one family after another), the summary, then four Geweke runs
# of gaussian :all in parallel. Resumable: rerun the same command (Geweke reruns from scratch).
#   nohup caffeinate -ims sh bench/phase6f_run.sh > bench/logs/phase6f_launcher.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
mkdir -p bench/logs
K=${K:-8}
fam() {   # name, then harness keys
    name=$1; shift
    echo "$(date '+%F %T') family $name"
    i=1
    while [ "$i" -le "$K" ]; do
        OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase6e_z03.jl models=gaussian out=bench/phase6f_$name.csv "$@" shard=$i/$K \
            > bench/logs/phase6f_${name}_shard$i.log 2>&1 &
        i=$((i + 1))
    done
    wait
}
fam base dgp=hedonic gamma=-1,1,1 n=500
fam z3 dgp=hedonic gamma=-1,1,3 n=500
fam sim500 dgp=sim n=500
fam sim2000 dgp=sim n=2000
NF=$(cat bench/logs/phase6f_*_shard*.log | grep -c FAILED)
julia --project=. bench/phase6f_summary.jl > bench/phase6f_summary.md 2>&1
echo "$(date '+%F %T') families done; $NF failed tasks; summary in bench/phase6f_summary.md; start Geweke"
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_GC_THREADS=1 CM_HIERR=1 CM_CONFIGS=gaussian:cluster:all
julia --project=. bench/geweke.jl > bench/logs/phase6f_geweke_500k.log 2>&1 &
CM_R3=1 julia --project=. bench/geweke.jl 200000 200000 > bench/logs/phase6f_geweke_r3.log 2>&1 &
CM_RIDGE=1 julia --project=. bench/geweke.jl 200000 200000 > bench/logs/phase6f_geweke_ridge.log 2>&1 &
CM_COLLAPSED_STEPS=20 julia --project=. bench/geweke.jl 200000 200000 > bench/logs/phase6f_geweke_steps20.log 2>&1 &
wait
touch bench/logs/phase6f.done
echo "$(date '+%F %T') done; Geweke: $(grep 'max |z|' bench/logs/phase6f_geweke_*.log | tr '\n' ' ')"
