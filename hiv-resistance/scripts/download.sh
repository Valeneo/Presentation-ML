#!/usr/bin/env bash
# Fetch everything the project needs from the network, so a later run works offline.
#   bash scripts/download.sh [--model NAME]
# Uses curl or wget, whichever exists.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="facebook/esm2_t12_35M_UR50D"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

DATA_URL="https://hivdb.stanford.edu/download/GenoPhenoDatasets/PI_DataSet.txt"
DATA_OUT="data/raw/PI_DataSet.txt"
MIN_BYTES=500000

fetch() {  # fetch <url> <output>
  mkdir -p "$(dirname "$2")"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 --retry-delay 2 --connect-timeout 30 -o "$2" "$1"
  elif command -v wget >/dev/null 2>&1; then
    wget -q --tries=3 --timeout=30 -O "$2" "$1"
  else
    echo "need curl or wget installed" >&2; exit 1
  fi
}

echo "== dataset: Stanford HIV Drug Resistance Database (protease)"
if [[ -s "$DATA_OUT" ]] && [[ "$(wc -c < "$DATA_OUT")" -gt "$MIN_BYTES" ]]; then
  echo "   already present: $DATA_OUT ($(wc -c < "$DATA_OUT") bytes)"
else
  echo "   downloading $DATA_URL"
  fetch "$DATA_URL" "$DATA_OUT"
  SIZE="$(wc -c < "$DATA_OUT")"
  if [[ "$SIZE" -lt "$MIN_BYTES" ]]; then
    echo "   download looks truncated ($SIZE bytes); check your connection" >&2
    exit 1
  fi
  echo "   saved $DATA_OUT ($SIZE bytes)"
fi
echo "   rows: $(( $(wc -l < "$DATA_OUT") - 1 )) isolates"

echo "== model: $MODEL (HuggingFace, cached in ~/.cache/huggingface)"
python3 - "$MODEL" <<'PY'
import sys
name = sys.argv[1]
try:
    from transformers import AutoModel, AutoTokenizer
except ImportError:
    print("   transformers not installed yet; run scripts/setup.sh first")
    raise SystemExit(0)
AutoTokenizer.from_pretrained(name)
AutoModel.from_pretrained(name)
print(f"   cached {name}")
PY

echo "== done. Everything needed is on disk; the run works offline from here."
