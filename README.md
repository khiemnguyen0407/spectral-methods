# Spectral Methods for Differential Equations and Applications in Mechanics

Teaching material for the lecture series *Spectral Methods for Differential Equations and
Applications in Mechanics*, taught in 2017
([curriculum](https://www.mib.uni-stuttgart.de/en/chair1/teaching/spectral-methods/)).
Lectures, exercises and lecture notes: Lu Trong Khiem Nguyen.

The course follows L. N. Trefethen, *Spectral Methods in MATLAB* (SIAM, 2000). Its MATLAB
programs are adapted from the book's programs to suit the classroom, and every program is also
translated to Python, once with NumPy and once with PyTorch. Solutions to the exercises are
included as well; they are not part of the textbook.

## Contents

```
notes/                  the handwritten lecture notes of 2017, one PDF per chapter
slides/                 the lecture slides as Quarto (.qmd) files; build them into slides/TO-READ/
code/matlab/            the lecture programs in MATLAB:   p01.m ... p37.m, cheb.m, chebfft.m, lgwt.m
code/python/            the same programs in Python:     p01_np.py, p01_torch.py, ..., cheb_np.py, ...
exercises/matlab/       solutions to the exercises in MATLAB: ex1.m, ex9.m, ex37.m, ...
exercises/python/       the same solutions in Python:         ex1_np.py, ex1_torch.py, ...
workshops/              other lectures: periodic homogenization with spectral methods (Clausthal)
```

After building the slides (see [Building the slides](#building-the-slides)), open
`slides/TO-READ/index.html` for an overview of all chapters with links to the slides.

| Chapter (Trefethen) | Notes and slides | Programs | Exercises |
|:--|:-:|:--|:--|
| 1 Differentiation matrices | yes | p01, p02 | ex1 |
| 2 Unbounded grids: the semidiscrete Fourier transform | yes | p03 | |
| 3 Periodic grids: the DFT and FFT | yes | p04, p05, p06 | ex9, ex37, dnlsRungeKutta |
| 5 Polynomial interpolation and clustered grids | yes | p09 | |
| 6 Chebyshev differentiation matrices | yes | p10, p11, p12 | |
| 7 Boundary value problems | yes | p13–p17, p16B | chebDirectDiagonal, ex72, ex74 |
| 8 Chebyshev series and the FFT | yes | p18, p19, p20 | ex82 |
| 9 Eigenvalues and pseudospectra | | p21 | |
| 10 Time-stepping and stability regions | | p27, kdvRungeKutta | ex101–ex105 |
| 13 More about boundary conditions | | p32–p37 | ex133 |

## Running the programs

MATLAB: open `code/matlab/` (or `exercises/matlab/`) and run a program by its name, e.g. `p14`.

Python: install the packages once,

    pip install -r code/python/requirements.txt

then run any program, from any folder:

    python code/python/p14_np.py        # NumPy version
    python code/python/p14_torch.py     # PyTorch version (uses a GPU if one is available)
    python exercises/python/ex74_np.py

Each Python file starts with a short description of the problem; changes from the MATLAB
original are marked with comments. The exercise programs find the shared functions (`cheb`,
`chebfft`) in `code/` by themselves.

## Building the slides

The rendered slides are not stored in the repository: you build them from the `.qmd` files
with [Quarto](https://quarto.org). Every chapter becomes two files in `slides/TO-READ/`:

- `chap_XX.html`: the slides in the browser (reveal.js), in a single self-contained file.
  Press <kbd>F</kbd> for full screen, <kbd>S</kbd> for speaker notes and <kbd>Esc</kbd> for an
  overview. The equations are typeset by MathJax, which needs an internet connection.
- `chap_XX.pdf`: the same slides as a PDF (LaTeX Beamer).

`slides/TO-READ/index.html` links all of them.

**What you need**

1. [Quarto](https://quarto.org/docs/get-started/) 1.5 or later.
2. A LaTeX installation with LuaLaTeX for the PDF files, e.g. TeX Live. Alternatively, run
   `quarto install tinytex`; Quarto then installs missing LaTeX packages by itself.
3. Python 3 with NumPy, SciPy, Matplotlib and Jupyter. The slides run the NumPy programs in
   `code/python/` to draw their figures; PyTorch is not needed for the slides.

       pip install numpy scipy matplotlib jupyter

**Building**

    cd slides
    ./render.sh                         # all chapters, HTML and PDF (a few minutes)
    ./render.sh chap_03.qmd             # one chapter, HTML and PDF
    ./render.sh chap_03.qmd --to revealjs   # one chapter, HTML only (--to beamer: PDF only)

The first build runs all the code; later builds re-run only the chapters that changed (the
results are cached in `slides/_freeze/`). On Windows without a Bash shell, run
`quarto render` inside `slides/` instead of `./render.sh`.

If the Python with these packages is not the first `python3` on your `PATH` (for example a
conda environment that is not activated), tell Quarto where it is: create the file
`slides/_environment.local` with one line such as

    QUARTO_PYTHON=/home/<user>/anaconda3/bin/python

This file stays on your computer; it is not committed. To change the slides themselves (styles,
box classes, the PDF layout), see [slides/README.md](slides/README.md).

## Acknowledgement

All of the intellectual content of this lecture series is credited to Prof. Lloyd N. Trefethen
and his ready-to-use MATLAB programs. His well-written textbook made these lectures possible;
please refer to it for the full story.
