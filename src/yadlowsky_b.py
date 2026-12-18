"""
This file contains all the functions necessary to construct Yadlowski bounds on the ATE under
unobserved confounding situation using Gamma selection bias. 

The equations and model structure is based on Yadlowsky et al. (2022).
The implementation follows example 9 from the CausalBoundingEngine documentation, which
shows how to expand an existing class to include a new type of bound.

Paper: Yadlowsky, Namkoong, Basu, Duchi, Tian (2022), "Bounds on the conditional
and average treatment effect with unobserved confounding factors",
Annals of Statistics 50(5), 2587-2615.

"""
# region Initialisation and constants
import typing
import bisect

from dataclasses import dataclass

import numpy as np
import xgboost as xgb
from causalboundingengine.algorithms.algorithm import Algorithm  # type: ignore[typeMissingStubs]
from causalboundingengine.scenarios import BinaryConf
from scipy.stats import norm  # type: ignore[typeMissingStubs]
from src.figures import plot_fig2_Yadl_replica

DEFAULT_PARAMS = {"n_estimators":150, 
                        "max_depth":2,
                        "learning_rate":0.1,
                        "reg_lambda":1e-3,
                        "min_child_weight":1e-3,
                        "tree_method":"hist",
                        "n_jobs":1}

GAMMA_RANGE = [1.0, 1.5, 5, 10]
# endregion

# region estimate Theta
# theta_1(x): worst-case value of E[Y(1) | X=x, Z=0]  (paper Eq. 5, 17-20)

def psi(y:float, theta:float, gamma:float):
    """Estimate function psi_theta(y) = (y-theta)_+ - Gamma (y-theta)_-   (Eq. 17)."""
    r = y - theta
    return np.where(r > 0, r, 0.0) - gamma * np.where(r < 0, -r, 0.0)

def gamma_loss_objective(gamma:float):
    """
    Custom objective for XGBoost Loss function based on eq. 19 & 20 Yadlowski et al. paper.
    
    This wrapped function follows xgboost practices for customised loss functions.
    It takes the true and predicted outcome values and evaluates the residual (y - theta).
    Note that the derivate of l_Gamma is equal to negative psi,  providing an easier optimisation
    problem.
   
    XGBoost needs the first and second derivative of the loss w.r.t. the prediction theta:
        d l / d theta   = -psi_theta(y)  = -( (y-theta)_+ - Gamma (y-theta)_- )
        d2 l / d theta2 = 1 if y > theta else Gamma
    """
    def objective(y_true:int, y_pred:int):
        r = y_true - y_pred # y - thetha
        grad = -np.where(r > 0, r, gamma * r)          # = -psi
        hess = np.where(r > 0, 1.0, gamma)
        return grad, hess
    return objective


def fit_theta(W, y, gamma:float, seed:int=0):
    """
    Estimate theta(x) using xgb.XGBRegressor and the objective function based on eq.19 & 20.
    
    Estimate theta(x) = argmin_theta  E[ l_Gamma(theta(X), Y(1)) | Z = 1 ]
    by gradient boosting with the loss of Eq. 20 as a custom XGBoost objective.
    See py:func:`.gamma_loss_objective` for more information on the custom objective.
    Pass `W`, `y` of the units of ONE treatment arm only. Returns a fitted model with .predict(W).

    The model starts at the sample mean (the Gamma = 1 minimiser) and each boosting round takes a
    Newton step on l_Gamma, so no re-weighting loop is needed.
    """
    model = xgb.XGBRegressor(objective=gamma_loss_objective(gamma), base_score=float(np.mean(y)),
                             random_state=seed, **DEFAULT_PARAMS)
    return model.fit(W, y)

# endregion

# region Calculate scores per fold

def _lower_mean_scores(y:int, a, W, gamma:float, folds, classifier, eps, seed):
    """
    Calculate tau per fold.

    Args:
        y: Observed outcome for each individual
        a: Treated indivduals
        gamma: Selection bias
        folds: Folds incorporating both training and testing data for estimating effect.
        classifier: model selected for fitting and predicting the probability
        eps: minimum propensity score, necessary for constructing e1
        seed: random seed

    Per-unit scores T_i whose mean estimates mu_1^- (lower bound on E[Y(1)]):

        T = A*Y + (1-A)*theta(X) + A * psi_theta(X)(Y) * e0(X) / (nu(X) * e1(X))

    with propensity e1(x) = P(A=1|x) and weight nu(x) = P(Y >= theta(x) | A=1, x) + 
    Gamma * P(Y < theta(x) | A=1, x).   (Eq. 26)
    Nuisances are fit on the other folds (cross-fitting, Eq. 29).
    """
    T = np.empty(len(y))
    for train, test in folds:
        treated = train[a[train] == 1] # get treated out of training data

        theta_model = fit_theta(W[treated], y[treated], gamma, seed=seed)
        theta_treated = theta_model.predict(W[treated])
        theta_test = theta_model.predict(W[test])

        #propsensity score estimation
        classifier = xgb.XGBClassifier(**DEFAULT_PARAMS) #try to improve the classifier yourself!
        e1 = classifier.fit(W[train], a[train]).predict_proba(W[test])[:, 1]
        e1 = np.clip(e1, eps, 1 - eps)

        p_low = classifier.fit(W[treated], y[treated] < theta_treated).predict_proba(W[test])[:, 1]
        nu = 1.0 + (gamma - 1.0) * p_low               # = P(Y>=theta) + Gamma*P(Y<theta)

        T[test] = (a[test] * y[test] #eq. 29
                   + (1 - a[test]) * theta_test
                   + a[test] * psi(y[test], theta_test, gamma) * (1 - e1) / (nu * e1))
    return T

# endregion

# region ATE Bounds

@dataclass
class YadlowskyResult:
    lower: float
    upper: float
    se_lower: float
    se_upper: float
    gamma: float


def yadlowsky_ate(X, Y, covariates=None, gamma:float=1, n_folds:int=5, seed:int=0, classifier=None, eps:float=0.01):
    """
    Estimate [tau^-, tau^+] for the ATE under the Gamma-selection-bias model. 
    
    Args:
        X : binary treatment
        Y : outcome
        covariates : (n, d) array or None
        gamma: selection bias
        n_folds: number of folds over which to train and test
        seed: random seed
        classifier: classifier selection in case students want to experiment with e.g. RandomForest
        eps: 
    
    The upper bound for E[Y(1)] / lower bound for E[Y(0)] come from the symmetry
    "bound -Y instead of Y" / "swap the roles of treated and control".
    tau^- = mu_1^- - mu_0^+ ,  tau^+ = mu_1^+ - mu_0^-  (Eq. 24-25)
    """
    if gamma < 1:
        raise ValueError("Gamma must be >= 1 (Gamma = 1 means no unobserved confounding)")
    a = np.asarray(X).astype(int)
    y = np.asarray(Y).astype(float)
    n = len(y)
    W = np.zeros((n, 1)) if covariates is None else np.asarray(covariates, float).reshape(n, -1)

    # shared cross-fitting folds for all four one-sided bounds
    idx = np.random.default_rng(seed).permutation(n)
    parts = np.array_split(idx, n_folds)
    folds = [(np.concatenate([p for j, p in enumerate(parts) if j != k]), parts[k]) for k in range(n_folds)]

    # write S as loop or list comprehension instead
    S = lambda yy, aa: _lower_mean_scores(yy, aa, W, gamma, folds, classifier, eps, seed)
    lo_scores = S(y, a) + S(-y, 1 - a)          # tau^- = mu_1^- - mu_0^+
    up_scores = -(S(-y, a) + S(y, 1 - a))       # tau^+ = mu_1^+ - mu_0^-
    return YadlowskyResult(lower=lo_scores.mean(), upper=up_scores.mean(),
                           se_lower=lo_scores.std(ddof=1) / np.sqrt(n),
                           se_upper=up_scores.std(ddof=1) / np.sqrt(n), gamma=gamma)

# end region

# region Expand CausalBoundingEngine

class YadlowskyBounds(Algorithm):
    """Yadlowsky et al. (2022) ATE bounds. Extra args: covariates, gamma, n_folds, seed."""

    def _compute_ATE(self, X, Y, covariates=None, gamma=1.5) -> tuple[float, float]:
        # `Z` (the package's instrument) and any other leftovers land in **kwargs and are ignored
        res = yadlowsky_ate(X, Y, covariates=covariates, gamma=gamma)
        return float(res.lower), float(res.upper)


class YadlowskyConf(BinaryConf): # explain diff with class above
    """
    Extend BinaryConf class with personalised Yadlowski bounds calculation for ATE.
    """
    AVAILABLE_ALGORITHMS = {
        **BinaryConf.AVAILABLE_ALGORITHMS,
        "ATE": {
            **BinaryConf.AVAILABLE_ALGORITHMS["ATE"],
            "yadlowsky": YadlowskyBounds,
        },
    }

# endregion

# region Construct Yadl. bounds

def create_yadlowski_scenarios(data_dict:dict[str, typing.Any]) -> tuple[YadlowskyConf]:
    """
    Create Yadlowski scenarios using extended :py:class:`.YadlowskiConf' based on `.BinaryConf`.

    Args:
        data_dict: Synthetic data containing both a with and without confounding scenario.

    Returns:
        Tuple with Yadlowski bounds for confounding and no confounding scenario.
    """
    yadl_conf = YadlowskyConf(data_dict["treatment_conf"], data_dict["employed_conf"])
    yadl_unconf = YadlowskyConf(data_dict["treatment_unconf"], data_dict["employed_unconf"])
    return (yadl_conf, yadl_unconf)

def calculate_yadlowski_bounds(beta_u: float, data_dict:dict[str, typing.Any]) -> dict[tuple[float | int,  str], list[float, float]]:
    """
    Calculate yadlowski bounds for different gamma's and both scenario's.

    Args:
        beta_u: strength of the confounding variable.
        data_dict: Synthetic data containing both a with and without confounding scenario.

    Returns:
        Dictionary with gamma and scenario type (keys) and the lower and upper Yadlowski bound (values).
    """
    yadl_scenarios = create_yadlowski_scenarios(data_dict=data_dict)
    covars = data_dict["X"]
    results_yadl = {}
    types = ["Conf", "Unconf"]
    GAMMA_RANGE_EXP = bisect.insort(GAMMA_RANGE, np.exp(beta_u))
    for scen, scen_type in zip(yadl_scenarios, types):
        for g in GAMMA_RANGE:
            lo, hi = scen.ATE.yadlowsky(covariates=covars, gamma=g)
            results_yadl[(g, scen_type)] = [lo, hi] # keys are gamma and scenario type
    return results_yadl


def construct_yadlowski_bounds(beta_u:float, data_dict) -> dict[tuple[float | int,  str], list[float, float]]:
    """
    Combine the calculation and plotting functions of Yadlowski Bounds to present results in pdf.

    Args:
        beta_u: strength of the confounding variable.
        data_dict: Synthetic data containing both a with and without confounding scenario.

    Returns:
        Dictionary with all Yadlowski bounds for compare plot function. 
    """
    res_yadl = calculate_yadlowski_bounds(beta_u, data_dict)

    # separate results for confounding and unconfounding situation for plotting purposes:
    results_yadl_conf = {k[0]: res_yadl[k] for k in res_yadl.keys() if "Conf" in k[1]}
    results_yadl_unconf = {k[0]: res_yadl[k] for k in res_yadl.keys() if "Conf" not in k[1]}

    plot_fig2_Yadl_replica(results_dict=results_yadl_conf, true_ate= data_dict["true_ate_conf"])
    plot_fig2_Yadl_replica(results_dict=results_yadl_unconf, true_ate= data_dict["true_ate_unconf"], type_scen="Unconfounding")

    return res_yadl

# endregion