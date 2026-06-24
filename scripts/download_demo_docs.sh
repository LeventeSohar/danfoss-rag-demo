#!/usr/bin/env bash
# Download 5 public Danfoss engineering PDFs into /docs for demo purposes.
# All URLs are from files.danfoss.com (Danfoss's official document server).
# They redirect to assets.danfoss.com — curl -L follows automatically.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOCS_DIR="$SCRIPT_DIR/../docs"

mkdir -p "$DOCS_DIR"

FILENAMES=(
  "fc302_programming_guide.pdf"
  "fc302_design_guide.pdf"
  "fc302_operating_guide.pdf"
  "fc102_hvac_drive_manual.pdf"
  "fc202_aqua_drive_operating_guide.pdf"
)

URLS=(
  "https://files.danfoss.com/download/Drives/MG33MP02.pdf"
  "https://files.danfoss.com/download/Drives/MG33BF02.pdf"
  "https://files.danfoss.com/download/Drives/MG34U502.pdf"
  "https://files.danfoss.com/download/Drives/MG11AK22.pdf"
  "https://files.danfoss.com/download/Drives/DrivesMG21A502.pdf"
)

echo "Downloading Danfoss engineering documents to: $DOCS_DIR"
echo ""

for i in "${!FILENAMES[@]}"; do
  filename="${FILENAMES[$i]}"
  url="${URLS[$i]}"
  dest="$DOCS_DIR/$filename"

  if [[ -f "$dest" ]]; then
    echo "  SKIP  $filename (already exists)"
    continue
  fi

  echo "  GET   $filename"
  echo "        $url"
  if curl -fsSLk --retry 3 --retry-delay 2 -o "$dest" "$url"; then
    size=$(du -h "$dest" | cut -f1)
    echo "        → saved ($size)"
  else
    echo "  FAIL  $filename — check URL or network connection"
    rm -f "$dest"
  fi
  echo ""
done

echo "Done. Drop the docs/ folder into your RAG demo, then run:"
echo "  python scripts/ingest_docs.py"
echo "  streamlit run app.py"
