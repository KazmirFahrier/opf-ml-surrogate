# Paper

**Learning Fast Surrogates for AC Optimal Power Flow: A Physics-Grounded Benchmark of Four Model Families on Standard Grids.**

| File | What it is |
|------|------------|
| `OPF_ML_Paper.pdf` | The paper, revised in December 2026. Its section "Corrections" lists what changed. |
| `OPF_ML_Paper.docx` | Word version of **July 2026**. It still has the old numbers and claims. |
| `paper.tex` | IEEEtran LaTeX source (for conference/journal submission). |
| `figures/` | The figures as PNG and PDF. |
| `tmlr/` | Second paper: which training grid transfers best. |

The results come from the scripts in this repository. The top-level `README.md`
("Reproducing the results") has the commands for the dispatch, security and transfer
results, and `docs/results/README.md` names the script behind each file. Some transfer
figures from July 2026 have no script.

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
