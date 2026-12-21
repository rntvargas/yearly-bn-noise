# yearly-bn-noise

Code and results for the manuscript **"Do yearly Bayesian networks of university performance change, or does the noise?"** (in preparation).

Bayesian networks learned separately for each year are often read as history: a new edge, a new mechanism. This repository measures how many edges would come and go if nothing had changed. It uses the CWTS Leiden Ranking Open Edition 2024: nine indicators, 14 overlapping four-year windows (2006–2009 to 2019–2022) and six balanced panels of 545 to 1,348 universities.

![Observed change and change produced by swapping windows](figures/fig2_change_vs_swap.png)

## Main results

| Question | Result |
| --- | --- |
| Edges that differ between consecutive windows | 1.95 on average |
| Same, after swapping the two windows at random within universities | 1.58 |
| Consecutive pairs where the edge test gives p ≤ 0.05 | 4 of 78 |
| Consecutive pairs where the test on all pairs of indicators gives p ≤ 0.05 | 47 of 78 |
| Edges with no direction determined by the data | 503 of 793 (63%) |

The relations do change, but slowly, and the edges of the diagrams are a poor guide to that change. The share of noise depends on the specification: with five classes instead of four, swapping explains only half of the consecutive changes.

## Contents

| Path | What it holds |
| --- | --- |
| `src/bnexact.c` | Exact structure learning (dynamic programming), tabu search, equivalence classes, paired permutation test, cluster bootstrap |
| `src/pairtest.c` | Permutation test on the cross-tabulations of all pairs of indicators, without any network |
| `scripts/common.py` | Python wrapper; compiles the C code on first use |
| `scripts/01_prepare_data.py` | Downloads the sources and builds the panels |
| `scripts/02_permutation_tests.py` | Tests between windows and for single edges (Table 3) |
| `scripts/03_sources_of_variation.py` | Edge confidence, publication noise, direction, analyst choices |
| `scripts/04_simulations.py` | Changes when nothing changes, false alarms and power (Table 4) |
| `scripts/05_robustness.py` | Europe only, other classes and scores (Table 5) |
| `scripts/06_figures.py` | Figures 1 to 6 |
| `data/` | Processed panels, ready to use |
| `results/`, `figures/` | Output of the scripts |

## How to run

You need Python 3.10 or later and `gcc` with OpenMP. The code was run on Linux; on Windows use WSL.

```bash
pip install -r requirements.txt
cd scripts
python 02_permutation_tests.py
python 03_sources_of_variation.py
python 04_simulations.py          # add --reps 5 for a quick trial
python 05_robustness.py
python 06_figures.py
```

`01_prepare_data.py` is only needed to rebuild `data/` from the sources (it downloads 265 MB and checks the MD5 published on Zenodo). The scripts write over `results/` and `figures/`. All random seeds are fixed. Scripts 02 and 04 are the slow ones: 02 takes about 25 minutes on two cores.

To compare two periods of your own panel, with units in the same order in both:

```python
import numpy as np
from common import ptest, pairtest, ranks

d, g1, g2, p, _ = ptest(ranks(period1), ranks(period2), np.arange(len(period1)))
print("edges that differ:", d[0, 0], "expected:", d[1:, 0].mean(), "p:", p[0])
print("all pairs (observed, expected, p):", pairtest(ranks(period1), ranks(period2), np.arange(len(period1))))
```

Run it from `scripts/`. It takes numeric arrays (units × variables) with up to 14 variables.

## Data

`data/panels.npz` has one array per field (`All`, `BHS`, `LES`, `MCS`, `PSE`, `SSH`) of universities × 14 windows × 9 indicators, in this order: GDP per capita, Size, Collab, IntCollab, Industry, Local, Distant, OA, Impact. The arrays ending in `_c` give the country of each university. `data/stability_sd.npz` has the standard deviations derived from the published stability intervals.

- Van Eck, N. J. (2024). *CWTS Leiden Ranking Open Edition 2024 – Results*. Zenodo. https://doi.org/10.5281/zenodo.13868018 (CC0)
- GDP and population: Our World in Data, [CO2 dataset](https://github.com/owid/co2-data) (CC BY 4.0)

## Authors

- Renato Quispe Vargas, Universidad Nacional del Altiplano, Puno, Peru ([0009-0005-2367-7852](https://orcid.org/0009-0005-2367-7852))
- Patricia Arhuata Mamani ([0009-0003-2899-2937](https://orcid.org/0009-0003-2899-2937))
- Kenyi Blanca Escobedo Arapa ([0009-0001-7977-1523](https://orcid.org/0009-0001-7977-1523))
- Antonio Vicente Apaza Quispe ([0009-0006-9122-4844](https://orcid.org/0009-0006-9122-4844))

The code was written with Claude (Anthropic), as stated in the manuscript.

## Licence

Code: MIT (see `LICENSE`). The source data keep their own licences.
