# Balatro RL Technical Report

**Mastering Balatro Gold Stake Across All 15 Decks via Factored Pointer Reinforcement Learning and Zero-Leakage Common-Random-Numbers Lookahead**

Han Xia (夏寒), 2026.

[Read the technical report (PDF)](balatro-rl-tech-report.pdf)

This technical report describes the factored pointer-transformer reinforcement learning policy, multi-deck PPO training, Deck FiLM, common-random-numbers (CRN) lookahead, benchmark results and failure-mode analysis. The bundled benchmark files identify the research checkpoints (pre-FiLM U4550 and v5 U6050); the player mod's U33550 checkpoint is documented separately in the [project README](../../README.md).

## Included materials

- `balatro-rl-tech-report.pdf`: the paper as supplied by the author.
- `main.tex`, `references.bib`, `main.bbl`: LaTeX manuscript and bibliography.
- `generate_figures.py`: figure, table and result-macro generator.
- `data/`: benchmark JSON data and the training curve used by the report.
- `figures/`, `results_macros.tex`, `table_per_deck.tex`: prepared figures and generated table and result macros used in the manuscript.

## Build

To regenerate figures and numeric tables, install NumPy and Matplotlib and run the provided generator. With a TeX Live installation containing the packages loaded in `main.tex`, rebuild the manuscript as follows from this directory:

```sh
python -m pip install numpy matplotlib
python generate_figures.py
latexmk -pdf main.tex
```

The built document is `main.pdf`. These steps reproduce the paper assets from the included data and fixed experiments in the plotting script; the full RL training and evaluation pipeline is outside this report bundle.

## Cite the technical report

```bibtex
@techreport{xia2026balatrogoldstake,
  author = {Han Xia},
  title  = {Mastering Balatro Gold Stake Across All 15 Decks via Factored Pointer Reinforcement Learning and Zero-Leakage Common-Random-Numbers Lookahead},
  year   = {2026},
  type   = {Technical Report},
  url    = {https://github.com/WalterSumbon/balatro-ai/blob/main/docs/tech-report/balatro-rl-tech-report.pdf}
}
```

For the software and released checkpoint, see the repository's [software citation](../../CITATION.cff) and [license](../../LICENSE).
