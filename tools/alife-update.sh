#!/usr/bin/env bash
# alife-update.sh - update the box's alife engine from git and switch to it only if the build succeeds.
#
#   bash ~/alife-update.sh            # pull master, build, point ~/alife/bin/alife at the new binary
#   bash ~/alife-update.sh <ref>      # build a branch / tag / commit instead (e.g. a PR branch)
#
# Layout:
#   ~/alife-src            git clone of github.com/messerli-wallace/alife (public, https, no keys needed)
#   ~/alife/bin/alife      symlink to the current engine; runners and world_search use this path
#   ~/alife/bin/alife-<sha> one binary per built commit (the last 5 are kept)
# Running sims keep the binary they started with; only new runs pick up the new one.
set -euo pipefail
SRC="$HOME/alife-src"; BIN="$HOME/alife/bin"; REF="${1:-master}"
export PATH="$HOME/.cargo/bin:$PATH"
mkdir -p "$BIN"
[ -d "$SRC/.git" ] || git clone -q https://github.com/messerli-wallace/alife.git "$SRC"
cd "$SRC"
git fetch -q origin '+refs/heads/*:refs/remotes/origin/*'
if git rev-parse -q --verify "origin/$REF" >/dev/null; then git checkout -q --detach "origin/$REF"; else git checkout -q --detach "$REF"; fi
SHA=$(git rev-parse --short HEAD)
if [ -x "$BIN/alife-$SHA" ]; then echo "already built $SHA"; else
  nice cargo build -q --release
  cp target/release/alife "$BIN/alife-$SHA.tmp" && mv "$BIN/alife-$SHA.tmp" "$BIN/alife-$SHA"
fi
"$BIN/alife-$SHA" --help >/dev/null 2>&1 || { echo "new binary does not run; keeping the old one"; exit 1; }
ln -sfn "alife-$SHA" "$BIN/alife"
ls -1t "$BIN"/alife-* | tail -n +6 | xargs -r rm -f
echo "$(date -Is) engine -> $SHA ($(git log -1 --format=%s))" | tee -a "$BIN/updates.log"
