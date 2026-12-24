#!/bin/sh
# usage: gecko_check.sh NEO_PROJECT MODEL_DIR TMP_DIR   (NEO_PROJECT = compiled GeckoCheck + cp.txt)
cd "$(dirname "$0")/.." && python3 verify/gecko_compare.py jobs "$2" "$3/jobs.json" x \
 && java -cp "$1/build/classes/java/main:$(cat "$1/cp.txt")" verify.GeckoCheck "$2" "$3/jobs.json" "$3/verts.bin" 2>&1 | grep "GeckoLib loaded\|rror\|xception" \
 && python3 verify/gecko_compare.py check "$2" "$3/jobs.json" "$3/verts.bin"
