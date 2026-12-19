#!/bin/bash
# Files being written on the Colab Drive mount only upload once closed:
# every 15 min, copy the film and log to closed snapshots (big-snap.mkv, log-snap.txt).
D="$1"
while sleep 900; do
  cp "$D/big.mkv" "$D/big-snap.tmp" && mv -f "$D/big-snap.tmp" "$D/big-snap.mkv"
  cp "$D/log.txt" "$D/log-snap.txt"
done