"""Create figures to illustrate results of data generation and construction confidence bounds."""

# region Initialisation

import typing

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.patches import Patch
import plotly.graph_objects as go

GRAPH_POSITIONS = { #set positions circles manually for readability purposes
    "Education \nyears": (0, 0.8),
    "Training": (0.8, 0.8),
    "Employed": (1.6, 0.8),
    "Motivation": (1.2, 0),
}

STEEL_BLUE = "#6a9bcc"
WARM_ORANGE = "#d97757"
NEAR_BLACK = "#141413"
GREEN = "#279f79"
RED = "#961818"
FONT_INSTRUCTIONS={"size": 12, "family": "Times New Roman", "color": NEAR_BLACK}

# endregion

# region Graph functions

# region Comp bounds

def plot_compare_bounds(manski_b, entropy_b, yadl_b, true_ate, scen_type:str = "Confounding") -> None:
    """Plot a comparison of the different boudning methods."""
    methods_ate = [
        ("Manski (No Assumptions)", manski_b, STEEL_BLUE),
        ("Entropy (theta=0.1)", entropy_b, GREEN),
        ("Yadlowski", [yadl_b.lower, yadl_b.upper], WARM_ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(9, 5))

    for i, (label, bounds, color) in enumerate(methods_ate):
        width = bounds[1] - bounds[0]
        ax.barh(i, width, left=bounds[0], height=0.5, color=color,
                edgecolor=NEAR_BLACK, linewidth=0.8, alpha=0.85)
        ax.text(bounds[1] + 0.01, i, f"[{bounds[0]:.3f}, {bounds[1]:.3f}]",
                va="center", fontsize=9, color=NEAR_BLACK)

    ax.axvline(x=true_ate, color=NEAR_BLACK, linestyle="--", linewidth=2,
            label=f"True ATE = {true_ate:.2f}")

    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["Manski (No Assumptions)","Entropy (theta=0.1)", r"Yadlowski ($\Gamma$)"], fontdict=FONT_INSTRUCTIONS)
    ax.set_xlabel("Average Treatment Effect (ATE)", fontdict=FONT_INSTRUCTIONS)
    title = "Comparing Causal Bounds on the ATE "
    if scen_type == "Unconfounding":
        title += "under No Confounding"
    else: title += "under Unonbserved Confounding"
    ax.set_title(title, fontsize=20, fontdict=FONT_INSTRUCTIONS)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=10, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.show()

# endregion

# region DAG plot

def plot_dag() -> None:
    """Create Direct Acylic Graph of the case study Job Training Program."""
    triangle_graph = nx.DiGraph([ # Nodes and their relationship
        ("Training", "Employed"),
        ("Education \nyears", "Training"),
        ("Motivation", "Training"),
        ("Motivation", "Employed"),
    ])

    plt.figure(figsize=(4, 2))

    nx.draw(
        triangle_graph,
        GRAPH_POSITIONS,
        with_labels=True,
        node_size=4500,
        node_color="#279f79",
        edgecolors="black",
        width=1.0,
        font_size=9,
        font_weight="bold",
        arrowsize=18,
    )

    plt.title("DAG of our case study Job Training Program", fontdict = {"size": 20})
    plt.xlim(-0.4, 2.0)
    plt.ylim(-0.4, 1.3)
    plt.show()

# endregion
# region Density plot

def plot_density_treatment(data) -> None:
    """
    Plot density of treated and untreated cases in the Confounding vs No Confounding scenarios.
    
    Args:
        data: Dictionairy containing confounders, instruments, treatment and outcome data.
    
    """
    plots_data = [
        {
            "e": data["e_conf"],
            "t": data["treatment_conf"],
        },  # Confounded Setting
        {
            "e": data["e_unconf"],
            "t": data["treatment_unconf"],
        },  # Unconfounded Setting
    ]

    colors = {
        0: "#961818",
        1: "#4053b7",
    }

    with plt.rc_context({
        "font.size": 11,
        "font.family": "Times New Roman",
        "axes.titlesize": 14,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        }):
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(11, 4.5),
            sharey=True,
            constrained_layout=True,
        )

        fig.suptitle(
        "Treatment overlap Unonbserved Confounded vs. No Confounding Case",
        fontsize=16,
        fontweight="bold",)

        for ax, subset, title in zip(
            axes,
            plots_data,
            ["Unonbserved Confounded Setting", "No Confounding Setting"],
        ):
            for group, label in [(0, "Untreated"), (1, "Treated")]:
                ax.hist(
                    subset["e"][subset["t"] == group],
                    bins=20,
                    range=(0, 1),
                    density=True,
                    color=colors[group],
                    alpha=0.6,
                    edgecolor="white",
                    linewidth=0.5,
                )

            ax.set_title(title, pad=12, fontweight="normal")
            ax.set_xlabel(r"True propensity score", labelpad=10)
            ax.set_xlim(0, 1)
            ax.set_xticks(np.linspace(0, 1, 6))

            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
            ax.tick_params(axis="both", length=0, pad=7)

            for spine in ["left", "bottom"]:
                ax.spines[spine].set_color("#D1D5DB")

        axes[0].set_ylabel("Density", labelpad=10)

        legend_elements = [
            Patch(facecolor=colors[1], alpha=0.6, edgecolor="white", label="Treated"),
            Patch(
                facecolor=colors[0], alpha=0.6, edgecolor="white", label="Untreated"
            ),
        ]
        axes[1].legend(handles=legend_elements, frameon=False, fontsize=10)

        plt.show()

# endregion

# region Entropy Bound 

def plot_entropy_bounds(entro_results:dict[float, list[float]], ate_conf: float, ate_unconf: float) -> None:
    x_vals_plot = [i for i in entro_results.keys()]
    fig = go.Figure(data = [go.Scatter(x = x_vals_plot, y= [i[0][0] for i in entro_results.values()], line={"color": "crimson"}, name = "Confounding Lower")])
    fig.add_scatter(x = x_vals_plot, y= [i[0][1] for i in entro_results.values()], line={"color": "darkorange"}, name= "Confounding Upper")
    fig.add_scatter(x = x_vals_plot, y= [i[1][0] for i in entro_results.values()], line={"color": "lightblue"}, name= "No Confounding Lower")
    fig.add_scatter(x = x_vals_plot, y= [i[1][1] for i in entro_results.values()], line={"color": "darkblue"}, name= "No Confounding Upper")
    fig.update_layout(title_text=f"Entropy Bounds under Confounding and No Confounding for different theta's.",
                    title_font_size=18, width = 800, margin=dict(l=15, t = 50, r=15, b=15), height = 400)
    fig.update_xaxes(title_text='Theta', tickvals=x_vals_plot)
    fig.update_yaxes(title_text='Bound value')
    fig.add_hline(ate_unconf, line_dash = "dash", annotation_text= f"True ATE No Confounding: {ate_unconf:.2f}", annotation_position = "bottom right")
    fig.add_hline(ate_conf, line_dash = "dot", annotation_text= f"True ATE Confounding: {ate_conf:.2f}", annotation_position = "top right")
    fig.show()


import matplotlib.pyplot as plt
from matplotlib.figure import Figure


def plot_entropy_bounds2(entro_results: dict[float, list[list[float]]],
                        ate_conf: float, ate_unconf: float,
                        figsize: tuple[float, float] = (8, 4)) -> Figure:
    """entro_results[theta] = [[conf_lower, conf_upper], [unconf_lower, unconf_upper]]"""
    thetas = list(entro_results)
    fig, ax = plt.subplots(figsize=figsize)

    for label, (i, j), colour in [("Confounding Lower", (0, 0), "crimson"),
                                  ("Confounding Upper", (0, 1), "darkorange"),
                                  ("No Confounding Lower", (1, 0), "lightblue"),
                                  ("No Confounding Upper", (1, 1), "darkblue")]:
        ax.plot(thetas, [v[i][j] for v in entro_results.values()],
                color=colour, marker="o", markersize=4, label=label)

    # Higher ATE label goes above its line, lower one below, so they never overlap
    ates = [(ate_unconf, "--", "No Confounding"), (ate_conf, ":", "Confounding")]
    for k, (y, style, name) in enumerate(sorted(ates, reverse=True)):
        ax.axhline(y, color="black", linestyle=style, linewidth=1)
        ax.annotate(f"True ATE {name}: {y:.2f}", xy=(1, y), xycoords=ax.get_yaxis_transform(),
                    xytext=(-4, 4 if k == 0 else -4), textcoords="offset points",
                    ha="right", va="bottom" if k == 0 else "top", fontsize=9)

    ax.set(xticks=thetas, xlabel="Theta", ylabel="Bound value")
    ax.set_title("Entropy Bounds under Confounding and No Confounding for different theta's.", fontsize = 14,
    fontdict = FONT_INSTRUCTIONS)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    ax.grid(True, linestyle=':', alpha=0.6)
    fig.tight_layout()

# endregion

# region fig 2 Yadl repl 

def plot_fig2_Yadl_replica(results_dict:dict[str, list[float]], true_ate: float, type_scen:str = "Confounding") -> None: 

    # Extract and sort the gammas and their corresponding bounds
    gammas = sorted(results_dict.keys())
    lowers = [results_dict[g][0] for g in gammas]
    uppers = [results_dict[g][1] for g in gammas]

    plt.figure(figsize=(9, 5))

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

    plt.xlabel(r'Sensitivity Parameter $\Gamma$', fontsize=12)
    title = r"Average Treatment Effect (ATE) Bounds of $\Gamma$ "
    if type_scen == "Unconfounding":
        title += "under No Confounding"
    else: title += "under Unobserved Confounding"
    plt.ylabel('Average Treatment Effect (ATE) Bounds', fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(frameon=True, loc='upper left')

    plt.xlim(min(gammas), max(gammas))

    plt.tight_layout()
    plt.show()

# endregion

# endregion
