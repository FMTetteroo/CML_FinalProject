"""Calculate Manski and Entropy bounds with code based on `causalboudingengine.scenarios`."""

# region Initialisation

import typing
from causalboundingengine.scenarios import BinaryConf
from causalboundingengine.algorithms.entropybounds import Entropybounds
from src.figures import plot_entropy_bounds
import numpy as np

# endregion

# region Calculate bounds

def calculate_manski_bounds(data_dict:dict[str | typing.Any]) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Calculate Manski bounds for the (un)confounded case using `.causalboundingengine.scenarios`.
    
    Args:
        data_dict: Synthetic data containing both a with and without confounding scenario.

    Returns:
        Tuple containing two tuples, one for each scenario, which contain the upper and lower Manski
        bound values.
    """
    scenario_conf = BinaryConf(data_dict["treatment_conf"], data_dict["employed_conf"])
    scenario_unconf = BinaryConf(data_dict["treatment_unconf"], data_dict["employed_unconf"])
    manski_bounds_conf = scenario_conf.ATE.manski()
    manski_bounds_unconf = scenario_unconf.ATE.manski()
    return (manski_bounds_conf, manski_bounds_unconf)

def entropy_ate(T, Y, theta: float) -> tuple[float, float]:
    """
    Create new calculation ATE for entropy bounds to fix construction pyx original package.

    The original package only considers the situation of T==1 for constructing pyx. This function
    considers both treated and untreated people.

    Args:
        T: Array determining if someone is treated or untreated.
        Y: Array containing the observed outcomes for treated and untreated people.
        Theta: entropy threshold to consider for constructing the bound

    Returns:
        Upper and lower entropy bound 
    """
    pyx = np.array([[np.mean((Y == y) & (T == t)) for t in (0, 1)] for y in (0, 1)]) #fix mistake package
    lb1, ub1, _ = Entropybounds._ATE_optimization_cf(pyx, ub=theta, p=1, q=1)
    lb0, ub0, _ = Entropybounds._ATE_optimization_cf(pyx, ub=theta, p=1, q=0)
    return (lb1 - ub0, ub1 - lb0)

def calculate_entropy_bounds(data_dict: dict[str, typing.Any]) -> dict[float, list[tuple[float, float]]]:
    """
    Calculate the entropy bounds for different theta's and store them in a dictionary.

    Args:
        data_dict: Synthetic data containing both a with and without confounding scenario.

    Returns:
        Dictionary with the theta's as keys and a list with the upper/lower bound values of first
        the confounded and second the unconfounded case. 
    """
    entro_both = {}
    for i in np.round(np.linspace(0, 1, 10, endpoint=False), 2):
        entropy_bounds_conf  = entropy_ate(data_dict["treatment_conf"], data_dict["employed_conf"], i)
        entropy_bounds_unconf = entropy_ate(data_dict["treatment_unconf"], data_dict["employed_unconf"], i)
        entro_both[i] = [entropy_bounds_conf, entropy_bounds_unconf]
    return entro_both

def construct_entropy_bounds(data_dict: dict[str, typing.Any]) -> dict[float, list[tuple[float, float]]]:
    """
    Construct and plot entropy bounds.
    
    This function calls on :py:func:`.calculate_entropy_bounds` and :py:func:`.plot_entropy_bounds`
    for the computing and plotting tasks respectively.

    Args:
        data_dict: Synthetic data containing both a with and without confounding scenario.

    Returns:
        Dictionary with entropy bounds for plotting the comparison of bounds function.
    """
    entro_bounds = calculate_entropy_bounds(data_dict=data_dict)
    plot_entropy_bounds(entro_bounds, data_dict["true_ate_conf"], data_dict["true_ate_unconf"])

    return entro_bounds

# endregion
