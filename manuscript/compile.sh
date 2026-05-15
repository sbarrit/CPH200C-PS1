#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

mkdir -p figures tables
cp ../output/plots/pdf/*.pdf figures/ 2>/dev/null || true
cp ../output/tables/*.csv tables/ 2>/dev/null || true

pdflatex -interaction=nonstopmode -halt-on-error report.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error report.tex >/dev/null

rm -f report.aux report.log report.out report.toc report.fls report.fdb_latexmk
echo "built report.pdf"
