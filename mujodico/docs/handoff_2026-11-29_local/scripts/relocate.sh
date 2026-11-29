#!/bin/bash
# Rewrite the PACE absolute repo path in .py / .sh / .sbatch / .txt files to this machine's location.
# usage: ./relocate.sh /path/to/mujodico-main-dev
# The old workstation path (/home/gchou/PycharmProjects/mujodico-main-dev) is rewritten too, in case any file still has it.
set -e
NEW=$(readlink -f "$1")
[ -d "$NEW/mujodico" ] || { echo "not a mujodico-main-dev checkout: $NEW"; exit 1; }
for OLD in /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev /home/gchou/PycharmProjects/mujodico-main-dev; do
  [ "$OLD" = "$NEW" ] && continue
  FILES=$(grep -rIl "$OLD" --include=*.py --include=*.sh --include=*.sbatch --include=*.txt "$NEW" --exclude-dir=.git --exclude-dir=.venv || true)
  [ -z "$FILES" ] && { echo "nothing to rewrite for $OLD"; continue; }
  echo "$FILES" | xargs sed -i "s|$OLD|$NEW|g"
  echo "rewrote $(echo "$FILES" | wc -l) files: $OLD -> $NEW"
done
