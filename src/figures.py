"""Create figures to illustrate results of data generation and construction confidence bounds."""

# region Initialisation

import typing

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.patches import Patch
import plotly.graph_objects as go

STEEL_BLUE = "#6a9bcc"
PURPLE = "#6a6acc"
WARM_ORANGE = "#d97757"
DARK_ORANGE = "#ba4d2a"
NEAR_BLACK = "#141413"
GREEN = "#279f79"
DARK_GREEN = "#18624a"
RED = "#961818"
FONT_INSTRUCTIONS={"size": 18, "family": "Times New Roman", "color": NEAR_BLACK}

# endregion

# region Graph functions

# region Comp bounds

def plot_compare_bounds(results_m, results_e, results_y, data_dict, beta_u, true_entropy) -> None:
    """
    Plot a comparison of the different boudning methods.
    
    Args:
        results_m: Manski bounds, tuple with first confounding then unconfounding bounds.
        results_e: Entropy bounds, dictionary with all bounds for both scenarios.
        results_y: Yadlowski bounds, dictionary with all bounds for both scenarios.
        data_dict: Synthetic data containing both a with and without confounding scenario.
        beta_u: strength of the confounding variable.
        true_entropy: Entropy of confounding variable motivation

    Returns:
        None, function simply renders the plot.
    """
    fig, ax = plt.subplots(figsize=(25, 20))

    methods = [
        ("Manski - confounded", results_m[0], STEEL_BLUE),
        ("Manski - unconfounded", results_m[1], PURPLE),
        (f"Entropy (θ={true_entropy}) - confounded",   results_e[true_entropy][0], GREEN),
        (f"Entropy (θ={true_entropy}) - unconfounded", results_e[true_entropy][1], DARK_GREEN),
        (f"Yadlowski (Γ = {np.exp(beta_u):.2f}) - confounded", results_y[(np.exp(beta_u), "Conf")], WARM_ORANGE),
        (f"Yadlowski (Γ = {np.exp(beta_u):.2f})- unconfounded", results_y[(np.exp(beta_u), "Unconf")], DARK_ORANGE),
    ]

    for i, (label, (lo, hi), color) in enumerate(methods):
        # Add a small gap between method groups (every 2 bars)
        y = i + 0.4 * (i // 2)
        ax.barh(y, hi - lo, left=lo, height=0.6, color=color,
                edgecolor=NEAR_BLACK, linewidth=0.8, alpha=0.9)
        ax.text(hi + 0.01, y, f"[{lo:.3f}, {hi:.3f}]",
                va="center", fontsize=30, color=NEAR_BLACK)

    ax.set_yticks([i + 0.4 * (i // 2) for i in range(len(methods))])
    ax.set_yticklabels([m[0] for m in methods], fontdict=FONT_INSTRUCTIONS)
    ax.tick_params(axis="y", labelsize=40)
    ax.invert_yaxis()

    ax.axvline(x=data_dict["true_ate_conf"], color=NEAR_BLACK, linestyle=":", linewidth=2,
            label=f"True ATE Confounded = {data_dict["true_ate_conf"]:.2f}")
    ax.axvline(x=data_dict["true_ate_unconf"], color=NEAR_BLACK, linestyle="--", linewidth=2,
            label=f"True ATE No Confounding = {data_dict["true_ate_unconf"]:.2f}")

    ax.set_xlabel("Average Treatment Effect (ATE)", fontsize = 40, fontdict=FONT_INSTRUCTIONS)
    title = "Comparing Causal Bounds on the ATE with and without Unobserved Confounding "
    ax.set_title(title, fontsize=50, fontdict=FONT_INSTRUCTIONS)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=40, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.show()

# endregion

# region Entropy Bound 

def plot_entropy_bounds(entro_results: dict[float, list[tuple[float, float]]], ate_conf: float, ate_unconf: float) -> None:
    """
    Plot entropy bounds for the confounding and non confounding case.

    Args:
        entro_results: Dictionary containing bound results with theta values (keys) and a list with
        two tuples (values) containing first the confounding and then the non confounding lower and
        upper bound.
        ate_conf: True ate in the confounding case for drawing the horizontal line.
        ate_unconf: True in the non confounding case for drawing the horizontal line.

    Returns:
        None: the function's purpose is simply rendering the plot. 
    """
    thetas = list(entro_results)
    fig, ax = plt.subplots(figsize = (11,8))

    for label, (i, j), colour in [("C Lower", (0, 0), "crimson"),
                                  ("C Upper", (0, 1), "darkorange"),
                                  ("NC Lower", (1, 0), "lightblue"),
                                  ("NC Upper", (1, 1), "darkblue")]:
        ax.plot(thetas, [v[i][j] for v in entro_results.values()],
                color=colour, marker="o", markersize=4, label=label)

    # Higher ATE label goes above its line, lower one below, so they never overlap
    ates = [(ate_unconf, "--", "No Confounding"), (ate_conf, ":", "Confounding")]
    for k, (y, style, name) in enumerate(sorted(ates, reverse=True)):
        ax.axhline(y, color="black", linestyle=style, linewidth=1)
        ax.annotate(f"True ATE {name}: {y:.2f}", xy=(1, y), xycoords=ax.get_yaxis_transform(),
                    xytext=(-4, 4 if k == 0 else -4), textcoords="offset points",
                    ha="right", va="bottom" if k == 0 else "top", fontsize=14)

    ax.set(xticks=thetas, yticks = np.linspace(-0.6, 0.6, num = 7, endpoint = True), ylim=(-0.8, 0.8))
    ax.set_xlabel("Theta", fontdict = FONT_INSTRUCTIONS)
    ax.set_ylabel("Bound value", fontdict = FONT_INSTRUCTIONS)
    ax.set_title("Entropy Bounds under Confounding (C) and No Confounding (NC) for different theta's.", fontsize = 20,
    fontdict = FONT_INSTRUCTIONS)
    ax.legend(loc="lower left", frameon=True, fontsize = "large")
    ax.grid(True, linestyle=':', alpha=0.6)
    fig.tight_layout()

# endregion

# region fig 2 Yadl repl 

def plot_fig2_Yadl_replica(results_dict:dict[str, list[float]], true_ate: float, type_scen:str = "Confounding") -> None: 
    """
    Replicate figure 2 of the Yadlowski paper to illustrate the widening bounds as gamma increases.

    Args:
        results_dict: Dictionary containing the calculated Yadlowski bounds for each gamma and scenario.
        true_ate: True ate depending on the scenario parsed through.
        type_scen: Confounding or No Confounding to render correct titles.

    Returns:
        None: function simply renders the plot.
    """
    # Extract and sort the gammas and their corresponding bounds
    gammas = sorted(results_dict.keys())
    lowers = [results_dict[g][0] for g in gammas]
    uppers = [results_dict[g][1] for g in gammas]

    plt.figure(figsize=(11, 8))

    if type_scen == "Confounding":
        col = 'tab:blue'
    else: col = 'tab:red'

    # Plot the upper and lower bounds lines
    plt.plot(gammas, uppers, marker='o', color=col, label=r'Upper Bound ($\tau^+$)')
    plt.plot(gammas, lowers, marker='o', color=col, label=r'Lower Bound ($\tau^-$)')

    # Fill space between bounds
    plt.fill_between(gammas, lowers, uppers, color=col, alpha=0.15, label='range bounds')

    # Add true ATE as horizontal line
    plt.axhline(true_ate, color='gray', linestyle='--', linewidth=1, label='True ATE')

    plt.xlabel(r'Sensitivity Parameter $\Gamma$', fontsize=16)
    title = r"Average Treatment Effect (ATE) Bounds of $\Gamma$ "
    if type_scen == "Unconfounding":
        title += "under No Confounding"
    else: title += "under Unobserved Confounding"
    plt.ylabel('Average Treatment Effect (ATE) Bounds', fontsize=16)
    plt.title(title, fontsize=20)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(frameon=True, loc='upper left', fontsize = "large")

    plt.xlim(min(gammas), max(gammas))

    plt.tight_layout()
    plt.show()

# endregion

# endregion
