# Papers

| File | Paper |
|---|---|
| `paper1_dataset.tex` | Arrow-56: the dataset and how it was collected |
| `paper2_protocols.tex` | Protocols and policies: when and how the answer changes, generation rules, data and ethics |
| `paper3_results.tex` | Integration and comparative results: models, ablation, fusion, LLM judge, live test |

All three use IEEE two-column conference format (`IEEEtran`) and share `preamble.tex`, `refs.bib`, `numbers.tex`,
`figures/` and `tables/`.

## Compile in Overleaf

1. Zip this `papers/` folder and upload it as a new Overleaf project.
2. Menu → **Main document** → pick one of the three `paper*.tex` files. Compiler: pdfLaTeX.
3. Fill in the author names (search for `TODO (team)`).

## Regenerate after the data or results change

```powershell
python papers/figures/make_figures.py     # charts (vector PDF)
python papers/figures/paper_numbers.py    # numbers.tex (every number in the text) + tables/ from results/tables/
python tools/paper_shots.py               # UI screenshots (figures/ui/)
python papers/check_papers.py             # every citation, reference, figure and number macro resolves
```

Numbers in the text are macros from `numbers.tex` (for example `\NParticipants`), so they always match the data.
Every entry in `refs.bib` is a real, checked publication; add new ones only after checking them the same way.
