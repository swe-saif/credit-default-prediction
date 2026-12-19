# Paper: Join Leakage, Model Capacity and Model Selection in Credit Default Prediction

Version 2, built from the full study (`python -m credit_risk.study`). Version 1 (the single-run draft) is kept in `v1/`. See [CHECKLIST.md](CHECKLIST.md) for what remains before submission.

## Files

| File | Purpose |
|---|---|
| `main_bistek.tex` | Journal layout following the *Majalah Bisnis & IPTEK* guidelines (Times 12 pt, 1.15 spacing, APA references) |
| `main_ieee.tex` | Same paper in the IEEE two-column template |
| `abstract.tex`, `body.tex` | Shared text: edit these, not the wrappers |
| `numbers.tex` | **Generated.** Every number used in the text, as LaTeX macros (e.g. `\InflRF`) |
| `tables/*.tex` | **Generated** tables, except `base_paper.tex`, `pilot_audit.tex` and `fig_protocols_tikz.tex`, which are hand-written |
| `figures/fig_*.pdf` | **Generated** figures (`fig_protocols`, `fig_rank`, `fig_capacity`, `fig_records`); older figures belong to v1 |
| `scripts/make_assets.py` | Builds `numbers.tex`, the tables and the figures from `../reports/study/*.json` and `../reports/*.json` |
| `references.bib` | Bibliography |
| `IEEEtran.cls`, `IEEEtranN.bst`, `apacite.*`, `english.apc` | Bundled LaTeX style files |

## Rebuild after new results

```powershell
python -m credit_risk.study            # (re)run the experiments, writes reports/study/*.json
cd paper
python scripts/make_assets.py ../reports
latexmk -pdf main_bistek.tex
latexmk -pdf main_ieee.tex
```

No number in the text or tables is typed by hand, so the paper always matches the result files. On Overleaf, upload the whole `paper` folder (after running `make_assets.py` locally) and compile either main file.
