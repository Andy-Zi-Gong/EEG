# Main figure source

Compile `Study_design_TikZ.tex` and `Model_architecture_TikZ.tex` with `pdflatex` for Figures 1–2. The TeX distribution needs `standalone`, `tikz` and `lmodern`.

Generate Figures 3–7 with NumPy and Matplotlib 3.7.2. Run from the paper directory.

```sh
python -B figures/Render_main_figures.py --aggregate replay/aggregate --directed-transitions data/Supplementary_File_S2_Directed_transitions.csv --out rendered_figures
```

GPT (accessed through DeepSeek Harness) assisted with drafting the plotting code. See the manuscript for its AI disclosure and the figure captions.
