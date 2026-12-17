#!/usr/bin/env bash
# Render the lecture decks to TO-READ/ (HTML + PDF for every chapter).
#   ./render.sh                 all decks and the contents page
#   ./render.sh chap_03.qmd     one deck, both formats
# Needs a Python with numpy, scipy, matplotlib and jupyter: set QUARTO_PYTHON
# (or put it in _environment.local) if it is not the first python3 on PATH.
set -euo pipefail
cd "$(dirname "$0")"
if [[ -z "${QUARTO_PYTHON:-}" && -f _environment.local ]]; then
  export $(grep -E '^QUARTO_PYTHON=' _environment.local | xargs)
fi
export MPLBACKEND=Agg
quarto render "$@"
# A single-format render (e.g. --to beamer) can leave intermediate figure folders
# next to the outputs; the HTML embeds its images and the PDF contains its figures.
rm -rf TO-READ/*_files
