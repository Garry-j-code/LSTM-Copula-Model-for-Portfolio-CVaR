# Project report (LaTeX)

Build: `tectonic -X compile main.tex --outdir build` (output: `build/main.pdf`; a copy is `CVaR_Project_Report.pdf`).

- `chapters/`  one file per section, plus `abstract.tex` and `appendix.tex`
- `tables/`    generated from `../docs/results/*/README.md` by `scripts/build_tables.py`
               (and the commit history by `scripts/build_gitlog.py`); do not edit by hand
- `figures/`   copies of the PNGs in `docs/results/`
- `refs.bib`   bibliography
