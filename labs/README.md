# Labs

| Notebook | Content |
|---|---|
| `lab5.ipynb` | Lab 5, uncertainty in the project: the footprint of EU gas imports (Mt CO2e/yr, delivered, GWP100) from 2015 to 2024, a hold-out back-test of linear, log-linear and persistence models, a 2030 simulation over import demand and the project's Monte Carlo intensities, supply and procurement scenarios, and the fan chart `fig_uncertainty.png` |

The notebook reads the project's stored data (`data/`) and the tables written by
`python main.py` (`outputs/tables/`), so it needs no network access. Jupyter is in a
separate `labs` environment, so the analysis environment stays minimal. To run it:

```bash
pixi run main              # once, if outputs/tables/ is missing
pixi run -e labs lab5      # execute the notebook in place
pixi run -e labs jupyter lab   # or open it interactively
```

The 2024 value of the historical series is checked against `portfolio_intensity.csv`
(108.25 Mt CO2e), so the lab and the paper use the same numbers.
