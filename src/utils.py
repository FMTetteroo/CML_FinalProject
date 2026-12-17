"""Helper functions for plotting graphs and data generation final project CML."""

# region Initialisation

import typing

import numpy as np
import pandas as pd   
from IPython.display import display, Markdown

COL_NAMES_CT = {0: "Y=0", 1: "Y=1", 2: "sth"}
INDEX_NAMES_CT = {0: "Treatment = 0 (C)", 1: "Treatment = 1 (T)"}

# endregion

# region Data generation

def sigmoid(t:float):
    return 1 / (1 + np.exp(-t))

def create_data(n: int, beta_u:float, seed: int = 33) -> dict:
    rng = np.random.default_rng(seed)
    covars = rng.normal(size=(n, 2))                 # observed covariates
    unobs_confounder = rng.binomial(1, 0.3, n)                 # motivation (unobserved)
    Uc = unobs_confounder - 0.5

    # Treatment 
    lin_t = 0.2 - 1.0 * covars[:, 0] - 0.4 * covars[:, 1]
    e_conf   = sigmoid(lin_t + beta_u * Uc)     # Motivation included in treatment propensity 
    e_unconf = sigmoid(lin_t)                   # No unobserved confounding by motivation 
    T_conf   = rng.binomial(1, e_conf)
    T_unconf = rng.binomial(1, e_unconf)

    # Outcome
    def potential_outcomes(t:int, confound_bool:bool = True) -> list[float]:
        if confound_bool:
            return sigmoid(-0.3 + 0.8 * t + 0.5 * covars[:, 0] + 0.2 * covars[:, 1] + beta_u * Uc)
        else:
            return sigmoid(-0.3 + 0.8 * t + 0.5 * covars[:, 0] + 0.2 * covars[:, 1])

    return {
        "X": covars,
        "motivation": unobs_confounder,
        "treatment_conf": T_conf,
        "treatment_unconf": T_unconf,
        "employed_conf": rng.binomial(1, potential_outcomes(T_conf)),
        "employed_unconf": rng.binomial(1, potential_outcomes(T_unconf, confound_bool = False)),
        "true_ate_conf":   np.mean(potential_outcomes(1)   - potential_outcomes(0)),
        "true_ate_unconf": np.mean(potential_outcomes(1, confound_bool=False) - potential_outcomes(0, confound_bool=False)),
    }

# endregion

# region Summary statistics

def summary_data_gen(data_gen: dict) -> None:
    """Create contingency table and summary statistics of generated data."""
    for suffix, title in [("conf", "Confounded setting"), ("unconf", "No confounding setting")]:
        table = pd.crosstab(data_gen[f"treatment_{suffix}"], data_gen[f"employed_{suffix}"],
                            margins=True, margins_name="Total"
                            ).rename(columns=COL_NAMES_CT, index=INDEX_NAMES_CT)
        lines = [["", *table.columns], *[[i, *r] for i, r in zip(table.index, table.values)]]
        lines.insert(1, ["---"] * len(lines[0]))   # header separator row
        md = "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)
        display(Markdown(f"{md}\n\n: {title}\n"))

# endregion