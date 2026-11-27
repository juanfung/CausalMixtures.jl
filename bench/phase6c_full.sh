#!/bin/sh
# bench/phase6c_full.sh -- the Phase 6c run as approved by the coordinator after the pilot (about 1 h on
# 8 processes). Blocks run one after another through bench/phase6c_run.sh; each is resumable.
#   n = 500, bench/phase6c.csv (common data across arms within an (r2, rep)):
#     1. r2 0.5, 0.95 x arms H, N, HD x 32 reps                 (192 tasks)
#     2. r2 0.5 x arms HW, NW x 32 reps                          (64 tasks)
#     3. r2 0.95 x arms HW, NW x 16 reps (they do not mix there; documented, not studied) (32 tasks)
#   n = 2000, bench/phase6c_n2000.csv: does the treated-type confusion (H4) fade with n?
#     4. r2 0.5, 0.95 x arms H, HD x 4 reps                      (16 tasks)
#
#   nohup caffeinate -ims sh bench/phase6c_full.sh > bench/logs/phase6c_full.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
mkdir -p bench/logs
R2=0.5,0.95 ARMS=H,N,HD REPS=32 sh bench/phase6c_run.sh
R2=0.5 ARMS=HW,NW REPS=32 sh bench/phase6c_run.sh
R2=0.95 ARMS=HW,NW REPS=16 sh bench/phase6c_run.sh
R2=0.5,0.95 ARMS=H,HD N=2000 REPS=4 OUT=bench/phase6c_n2000.csv sh bench/phase6c_run.sh
echo "$(date '+%F %T') phase6c_full: all blocks done"
touch bench/logs/phase6c_full.done
