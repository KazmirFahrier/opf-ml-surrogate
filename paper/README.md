# Paper

**Learning Fast Surrogates for AC Optimal Power Flow: A Physics-Grounded Benchmark of Four Model Families on Standard Grids.**

| File | What it is |
|------|------------|
| `OPF_ML_Paper.pdf` | Ready-to-read paper (rendered). |
| `OPF_ML_Paper.docx` | Editable Word version. |
| `paper.tex` | IEEEtran LaTeX source (for conference/journal submission). |
| `figures/` | All figures as PNG (raster) and PDF (vector). |

Every number and figure in the paper is produced by the code in this
repository; see the top-level `README.md` "Reproducing the paper" section.

## Compiling the LaTeX

`paper.tex` uses the standard `IEEEtran` class, which ships with every full TeX
distribution and with Overleaf. From this folder:

```bash
pdflatex paper.tex
pdflatex paper.tex      # second pass resolves references
```

Or drop `paper.tex` and `figures/` into a new Overleaf project and compile.
References are inline (`thebibliography`), so no BibTeX step is required.

The content (math, tables, figures, references) has been verified to compile;
if your TeX install lacks `IEEEtran`, install it with `tlmgr install ieeetran`
or use Overleaf.
