#!/bin/bash
# box_queue.sh - run a queue of alife jobs on a multi-GPU Linux box, one worker per GPU.
#
#   tmux new -d -s NAME 'bash ~/alife-src/tools/box_queue.sh runs/NAME 04:00 05:00'
#
# DIR/queue.txt holds one job per line: "<name>\t<alife args...>" (args are word-split, so no spaces
# inside values). Workers pop lines under a lock, run the engine with ALIFE_ADAPTER=<PCI bus id> and
# write DIR/<name>.log; progress goes to DIR/progress.txt. Lines can be appended or removed while it
# runs (take the lock: flock DIR/queue.lock sed -i ... DIR/queue.txt).
# Engine: $ALIFE_BIN, default ~/alife/bin/alife (the symlink alife-update.sh maintains).
set -u
DIR=$1; shift
BIN=${ALIFE_BIN:-$HOME/alife/bin/alife}
cd ~/alife && mkdir -p "$DIR"
Q=$DIR/queue.txt; L=$DIR/queue.lock
worker() {
  local bus=$1 line name args
  while true; do
    line=$(flock "$L" bash -c "head -1 '$Q'; sed -i 1d '$Q'")
    [ -z "$line" ] && break
    name=${line%%$'\t'*}; args=${line#*$'\t'}
    echo "$(date +%m-%d\ %H:%M) $bus start $name" >> "$DIR/progress.txt"
    # shellcheck disable=SC2086
    ALIFE_ADAPTER=$bus "$BIN" $args > "$DIR/$name.log" 2>&1
    echo "$(date +%m-%d\ %H:%M) $bus done $name rc=$?" >> "$DIR/progress.txt"
  done
}
for bus in "$@"; do worker "$bus" & done
wait
echo "$(date +%m-%d\ %H:%M) ALL DONE" >> "$DIR/progress.txt"
