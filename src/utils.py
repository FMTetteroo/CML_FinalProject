"""Helper functions for plotting graphs and data generation final project CML."""

# region Initialisation

import typing

import numpy as np

import pandas as pd   
from IPython.display import display_html 

COL_NAMES_CT = {0: "Y=0", 1: "Y=1"}
INDEX_NAMES_CT = {0: "Treatment = 0 (C)", 1: "Treatment = 1 (T)"}

# endregion

# region Data Generation

def sigmoid(t:float):
    return 1 / (1 + np.exp(-t))

def create_data(covars:typing.Any, n:int = 1000, beta_u:float= 0.8) -> dict[str, typing.Any]:
    """Generate distributions for outcome, treatment, and (unobserved) covariates."""
    data = {}
    rng = np.random.default_rng(42)

    motivation = rng.binomial(1, 0.5, n)              # unobserved confounder

    data["e_conf"] = sigmoid(0.6 - covars[:, 0] - 0.4 - covars[:, 1] + beta_u * (motivation + 0.3))
    data["e_unconf"] = sigmoid(0.6 - covars[:, 0] - 0.4 - covars[:, 1] + beta_u * 0)

    data["treatment_conf"] = rng.binomial(1, data["e_conf"])
    data["treatment_unconf"] = rng.binomial(1, data["e_unconf"])

    def potential_outcomes(treatment_level:int, confound_bool:bool = True) -> list[float]:
        if confound_bool:
            return sigmoid(-0.3 + 0.8 * treatment_level + 0.5 * covars[:, 0] + 0.7 * motivation)
        else:
            return sigmoid(-0.3 + 0.8 * treatment_level + 0.5 * covars[:, 0] + 0.7 * 2)

    data["employed_conf"] = rng.binomial(1, potential_outcomes(data["treatment_conf"]))                                   # outcome
    data["employed_unconf"] = rng.binomial(1, potential_outcomes(data["treatment_unconf"], confound_bool=False))                                   # outcome
    data["true_ate_conf"] = np.mean(potential_outcomes(1) - potential_outcomes(0)) #potential outcome for all people if treated or untreated 
    data["true_ate_unconf"] = np.mean(potential_outcomes(1,confound_bool=False) - potential_outcomes(0, confound_bool=False)) #potential outcome for all people if treated or untreated 
    data["gamma_true"] = np.exp(beta_u)

    return data


# endregion

# region summary statistics

def summary_data_gen(data_gen: dict[str, float | int], n_partic: int):
    """Create contingency table and summary statistics of generated data."""

    #print(f"Dataset: {n_partic} simulated participants for both the confounding and no confounding setting.")
    print(f"True ATE in No Confounding case: {data_gen["true_ate_unconf"]:.4f}")
    print(f"True ATE in Unobserved Confounded case: {data_gen["true_ate_conf"]:.4f}")

    table_c = pd.crosstab(data_gen["treatment_conf"], data_gen["employed_conf"], margins = True, margins_name = "Total", colnames=["Confounded Setting"], rownames=[""]).rename(columns = COL_NAMES_CT, index = INDEX_NAMES_CT)
    table_uc = pd.crosstab(data_gen["treatment_unconf"], data_gen["employed_unconf"], margins = True, margins_name="Total", colnames=["No Confounding Setting"], rownames=[""]).rename(columns = COL_NAMES_CT, index = INDEX_NAMES_CT)
    table_c.index.name = None # Slimmer table
    table_uc.index.name = None

    df1_styler = table_c.style.set_table_attributes("style='display:inline'")
    df2_styler = table_uc.style.set_table_attributes("style='display:inline'")
    display_html(df1_styler._repr_html_()+f"{' ':>50}"+df2_styler._repr_html_(), raw=True)

# endregion