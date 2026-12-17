# Lecture slides (Quarto)

One deck per chapter of the handwritten 2017 notes: `chap_01.qmd`, `chap_02.qmd`, ...
Each deck renders to two files in `TO-READ/`:

- `chap_XX.html`: reveal.js slides, self-contained (`embed-resources: true`, no `_files/`
  folder). Only MathJax is fetched from a CDN, so the equations need an internet connection.
- `chap_XX.pdf`: Beamer slides (LaTeX, compiled with LuaLaTeX).

`TO-READ/index.html` links all decks.

## Rendering

    ./render.sh                  # all decks + contents page
    ./render.sh chap_03.qmd      # one deck, HTML and PDF
    ./render.sh chap_03.qmd --to revealjs   # HTML only (--to beamer: PDF only)
    quarto preview chap_03.qmd   # live preview while editing

Requirements: Quarto >= 1.5, a TeX Live installation (beamer, tcolorbox, fvextra), and a
Python with numpy, scipy, matplotlib and jupyter. If that Python is not the first `python3`
on the PATH, put its path in `_environment.local`, e.g.
`QUARTO_PYTHON=/home/<user>/anaconda3/bin/python` (this file is not committed).
Code cells are cached in `_freeze/` and re-run only when a deck changes.

## Files

| File | Purpose |
|---|---|
| `_quarto.yml` | shared settings for both formats; output to `TO-READ/` |
| `spectral.css` | look of the HTML decks; lists the classes available in the `.qmd` files |
| `spectral.lua` | filter that maps those classes to LaTeX for the PDF (boxes, colours, code tabs -> one frame per tab, figure sizes) |
| `beamer-header.tex` | look of the PDF decks (colours, frame title, footer, box styles) |
| `figures/chap_XX/*.py` | slide-only figures (the programs themselves live in `../code/`) |

## Writing a slide

    ::: {.keybox} ... :::          red box: key question, definition, theorem, result
    ::: {.sidebox} ... :::         blue box: side calculation, remark, example
    [Examples]{.boxtitle}          caption line inside a box
    [text]{.red}                   emphasis (in maths: {\color{#c62a3d} ...})
    ## Title {.dense}              slightly smaller text for a long derivation
    ## Program 4 {.code-full}      a whole program; tabs NumPy / PyTorch / MATLAB {.html-only}
    ::: {.fig-fill style="width: 70%" pdf-height="0.6"}   a figure from a code cell

Maths must work in both MathJax and LaTeX: standard amsmath only, no `\newcommand`, no
`\tag`/`\label`, no raw HTML other than `<br>`.
