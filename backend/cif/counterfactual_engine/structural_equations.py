"""Structural Equation Interfaces and Linear Additive-Noise Implementation.

Explicitly models:
    X_i = f_i(PA_i, U_i) = beta_0 + sum_{p in PA_i} beta_p * X_p + U_i

Provides:
- Exact OLS fitting with parameter covariance matrix (for statistical uncertainty propagation)
- Exact additive-noise abduction: U_i = X_i - (beta_0 + sum beta_p * X_p)
- Deterministic forward evaluation given parent values and exogenous noise U_i
- Explicit residual storage and formula inspection
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression

from cif.schemas.counterfactual import StructuralEquationSpec


def _sigmoid(eta: np.ndarray | float) -> np.ndarray | float:
    clipped = np.clip(eta, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class StructuralEquationInterface(ABC):
    """Abstract contract for a single structural causal equation X_i = f_i(PA_i, U_i)."""

    variable: str
    parents: list[str]

    @abstractmethod
    def fit(self, df: pd.DataFrame) -> None:
        """Fit the structural equation from observed tabular data."""

    @abstractmethod
    def evaluate(self, parent_values: dict[str, float], noise: float) -> float:
        """Evaluate f_i(PA_i, U_i) for a single unit."""

    @abstractmethod
    def evaluate_batch(self, parent_frame: dict[str, np.ndarray], noise: np.ndarray) -> np.ndarray:
        """Evaluate f_i(PA_i, U_i) across a vectorized batch of units."""

    @abstractmethod
    def abduct_noise(self, observed_value: float, parent_values: dict[str, float]) -> float:
        """Infer exogenous noise U_i compatible with factual observation and parents."""

    @abstractmethod
    def to_spec(self) -> StructuralEquationSpec:
        """Export transparent serializable equation specification."""


@dataclass
class LinearAdditiveNoiseEquation(StructuralEquationInterface):
    """Linear Additive-Noise structural equation: X_i = beta_0 + sum(beta_p * PA_p) + U_i."""

    variable: str
    parents: list[str]
    intercept: float = 0.0
    coefficients: dict[str, float] = field(default_factory=dict)
    residuals: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    residual_mean: float = 0.0
    residual_std: float = 0.0
    r_squared: float | None = None
    sample_size: int = 0
    observed_min: float = 0.0
    observed_max: float = 0.0
    observed_p05: float = 0.0
    observed_p95: float = 0.0
    is_binary_observed: bool = False
    condition_number: float | None = None
    param_names: list[str] = field(default_factory=list)
    param_vector: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    param_cov: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=float))

    def fit(self, df: pd.DataFrame) -> None:
        y = df[self.variable].to_numpy(dtype=float)
        self.sample_size = int(len(y))
        self.observed_min = float(np.min(y))
        self.observed_max = float(np.max(y))
        self.observed_p05 = float(np.quantile(y, 0.05))
        self.observed_p95 = float(np.quantile(y, 0.95))
        uniq = sorted(float(v) for v in np.unique(y))
        self.is_binary_observed = uniq == [0.0, 1.0]

        if not self.parents:
            # Root node: X_i = mu_i + U_i
            mu = float(np.mean(y))
            resid = y - mu
            self.intercept = mu
            self.coefficients = {}
            self.residuals = resid
            self.residual_mean = float(np.mean(resid))
            self.residual_std = float(np.std(resid, ddof=1)) if len(resid) > 1 else 0.0
            self.r_squared = None
            self.condition_number = 1.0
            self.param_names = ["const"]
            self.param_vector = np.array([mu], dtype=float)
            var_mu = (float(np.var(y, ddof=1)) / max(len(y), 1)) if len(y) > 1 else 0.0
            self.param_cov = np.array([[var_mu]], dtype=float)
            return

        X_df = sm.add_constant(df[self.parents].astype(float), has_constant="add")
        ols = sm.OLS(y, X_df).fit(cov_type="HC3")
        self.intercept = float(ols.params["const"])
        self.coefficients = {p: float(ols.params[p]) for p in self.parents}
        self.residuals = np.asarray(ols.resid, dtype=float)
        self.residual_mean = float(np.mean(self.residuals))
        self.residual_std = float(np.std(self.residuals, ddof=1)) if len(self.residuals) > 1 else 0.0
        self.r_squared = float(ols.rsquared) if np.isfinite(ols.rsquared) else None
        self.condition_number = float(ols.condition_number) if np.isfinite(ols.condition_number) else None
        self.param_names = list(X_df.columns)
        self.param_vector = np.asarray(ols.params, dtype=float)
        self.param_cov = np.asarray(ols.cov_params(), dtype=float)

    def _deterministic_part(self, parent_values: dict[str, float]) -> float:
        val = self.intercept
        for p in self.parents:
            val += self.coefficients[p] * float(parent_values[p])
        return float(val)

    def evaluate(self, parent_values: dict[str, float], noise: float) -> float:
        return self._deterministic_part(parent_values) + float(noise)

    def evaluate_batch(self, parent_frame: dict[str, np.ndarray], noise: np.ndarray) -> np.ndarray:
        out = np.full(len(noise), self.intercept, dtype=float)
        for p in self.parents:
            out = out + self.coefficients[p] * np.asarray(parent_frame[p], dtype=float)
        return out + np.asarray(noise, dtype=float)

    def abduct_noise(self, observed_value: float, parent_values: dict[str, float]) -> float:
        return float(observed_value) - self._deterministic_part(parent_values)

    def sample_perturbed_copy(self, rng: np.random.Generator) -> LinearAdditiveNoiseEquation:
        """Draw a parameter-perturbed copy from N(beta_hat, Cov_HC3) for parametric uncertainty."""
        clone = LinearAdditiveNoiseEquation(
            variable=self.variable,
            parents=list(self.parents),
            intercept=self.intercept,
            coefficients=dict(self.coefficients),
            residuals=self.residuals.copy(),
            residual_mean=self.residual_mean,
            residual_std=self.residual_std,
            r_squared=self.r_squared,
            sample_size=self.sample_size,
            observed_min=self.observed_min,
            observed_max=self.observed_max,
            observed_p05=self.observed_p05,
            observed_p95=self.observed_p95,
            is_binary_observed=self.is_binary_observed,
            condition_number=self.condition_number,
            param_names=list(self.param_names),
            param_vector=self.param_vector.copy(),
            param_cov=self.param_cov.copy(),
        )
        if len(self.param_vector) == 0 or not np.all(np.isfinite(self.param_cov)):
            return clone
        # Symmetrize & jitter tiny eigenvalues for numerical PSD stability
        cov = 0.5 * (self.param_cov + self.param_cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 0.0)
        psd_cov = (eigvecs * eigvals) @ eigvecs.T
        draw = rng.multivariate_normal(self.param_vector, psd_cov)
        clone.intercept = float(draw[0])
        clone.coefficients = {p: float(draw[i + 1]) for i, p in enumerate(self.parents)}
        return clone

    def format_formula(self) -> str:
        terms = [f"{self.intercept:.4f}"]
        for p in self.parents:
            c = self.coefficients[p]
            sign = "+" if c >= 0 else "-"
            terms.append(f"{sign} {abs(c):.4f}*{p}")
        terms.append(f"+ U_{self.variable}")
        return f"{self.variable} = " + " ".join(terms)

    def to_spec(self) -> StructuralEquationSpec:
        assumptions = [
            f"Linear additive-noise assignment for '{self.variable}' given direct parents {self.parents or ['none (root node)']}.",
            f"Exogenous term U_{self.variable} is independent of all non-descendant exogenous terms.",
        ]
        if self.is_binary_observed:
            assumptions.append(
                f"'{self.variable}' is binary (0/1) in observed data; linear structural equation acts as a Linear Probability Model and may extrapolate outside [0, 1]."
            )
        return StructuralEquationSpec(
            variable=self.variable,
            parents=list(self.parents),
            equation_type="linear_additive_noise",
            intercept=round(self.intercept, 6),
            coefficients={k: round(v, 6) for k, v in self.coefficients.items()},
            residual_mean=round(self.residual_mean, 6),
            residual_std=round(self.residual_std, 6),
            r_squared=round(self.r_squared, 6) if self.r_squared is not None else None,
            sample_size=self.sample_size,
            observed_min=round(self.observed_min, 6),
            observed_max=round(self.observed_max, 6),
            observed_p05=round(self.observed_p05, 6),
            observed_p95=round(self.observed_p95, 6),
            is_binary_observed=self.is_binary_observed,
            condition_number=round(self.condition_number, 2) if self.condition_number is not None else None,
            formula_display=self.format_formula(),
            assumptions=assumptions,
        )


@dataclass
class LogisticBinaryStructuralEquation(StructuralEquationInterface):
    """Logistic structural equation for binary (0/1) variables: P(X_i = 1 | PA_i) = sigmoid(beta_0 + sum beta_p * PA_p).

    Uses latent logistic-threshold representation X_i = 1[eta_i + U_i > 0], U_i ~ Logistic(0, 1).
    - Interventional propagation produces strictly [0, 1]-bounded probabilities.
    - Individual counterfactuals compute the exact closed-form conditional probability
      P(X_i' = 1 | X_i = x_i, PA_i = pa_i, do(...)) in [0, 1] under latent logistic monotonicity.
    """

    variable: str
    parents: list[str]
    intercept: float = 0.0
    coefficients: dict[str, float] = field(default_factory=dict)
    residuals: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    residual_mean: float = 0.0
    residual_std: float = 0.0
    r_squared: float | None = None
    sample_size: int = 0
    observed_min: float = 0.0
    observed_max: float = 1.0
    observed_p05: float = 0.0
    observed_p95: float = 1.0
    is_binary_observed: bool = True
    condition_number: float | None = None
    param_names: list[str] = field(default_factory=list)
    param_vector: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    param_cov: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=float))
    used_regularized_fallback: bool = False

    def fit(self, df: pd.DataFrame) -> None:
        y = df[self.variable].to_numpy(dtype=float)
        self.sample_size = int(len(y))
        self.observed_min = float(np.min(y))
        self.observed_max = float(np.max(y))
        self.observed_p05 = float(np.quantile(y, 0.05))
        self.observed_p95 = float(np.quantile(y, 0.95))
        uniq = sorted(float(v) for v in np.unique(y))
        self.is_binary_observed = uniq == [0.0, 1.0]
        if not self.is_binary_observed:
            raise ValueError(
                f"LogisticBinaryStructuralEquation requires binary 0/1 observed values for '{self.variable}'; "
                f"found unique values {uniq[:6]}."
            )

        p_emp = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
        if not self.parents:
            logit_p = float(np.log(p_emp / (1.0 - p_emp)))
            self.intercept = logit_p
            self.coefficients = {}
            probs = np.full(len(y), p_emp, dtype=float)
            self.residuals = y - probs
            self.residual_mean = float(np.mean(self.residuals))
            self.residual_std = float(np.std(self.residuals, ddof=1)) if len(y) > 1 else 0.0
            self.r_squared = None
            self.condition_number = 1.0
            self.param_names = ["const"]
            self.param_vector = np.array([logit_p], dtype=float)
            # Delta-method asymptotic variance of log-odds: 1 / (n * p * (1 - p))
            var_logit = 1.0 / max(len(y) * p_emp * (1.0 - p_emp), 1e-6)
            self.param_cov = np.array([[var_logit]], dtype=float)
            self.used_regularized_fallback = False
            return

        X_df = sm.add_constant(df[self.parents].astype(float), has_constant="add")
        X_mat = X_df.to_numpy(dtype=float)
        try:
            self.condition_number = float(np.linalg.cond(X_mat))
        except Exception:
            self.condition_number = None

        fitted_mle = False
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = sm.Logit(y, X_df).fit(disp=False, maxiter=200)
            params = np.asarray(res.params, dtype=float)
            cov = np.asarray(res.cov_params(), dtype=float)
            if np.all(np.isfinite(params)) and np.all(np.isfinite(cov)) and np.max(np.abs(params)) < 25.0:
                self.intercept = float(res.params["const"])
                self.coefficients = {p: float(res.params[p]) for p in self.parents}
                self.param_names = list(X_df.columns)
                self.param_vector = params
                self.param_cov = cov
                probs = np.asarray(res.predict(X_df), dtype=float)
                self.r_squared = float(res.prsquared) if np.isfinite(res.prsquared) else None
                self.used_regularized_fallback = False
                fitted_mle = True
        except Exception:
            fitted_mle = False

        if not fitted_mle:
            # L2-regularized logistic fallback for quasi-complete separation
            clf = LogisticRegression(C=10.0, max_iter=1000, solver="lbfgs")
            clf.fit(df[self.parents].to_numpy(dtype=float), y.astype(int))
            self.intercept = float(clf.intercept_[0])
            self.coefficients = {p: float(clf.coef_[0][idx]) for idx, p in enumerate(self.parents)}
            self.param_names = list(X_df.columns)
            self.param_vector = np.array(
                [self.intercept, *[self.coefficients[p] for p in self.parents]], dtype=float
            )
            probs = clf.predict_proba(df[self.parents].to_numpy(dtype=float))[:, 1].astype(float)
            # Fisher information approximation with ridge stabilization
            w = np.clip(probs * (1.0 - probs), 1e-6, 0.25)
            info = (X_mat.T * w) @ X_mat + 0.1 * np.eye(X_mat.shape[1])
            self.param_cov = np.linalg.inv(info)
            ll_model = float(np.sum(y * np.log(np.clip(probs, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - probs, 1e-12, 1.0))))
            ll_null = float(np.sum(y * np.log(p_emp) + (1.0 - y) * np.log(1.0 - p_emp)))
            self.r_squared = float(1.0 - ll_model / ll_null) if abs(ll_null) > 1e-12 else None
            self.used_regularized_fallback = True

        self.residuals = y - probs
        self.residual_mean = float(np.mean(self.residuals))
        self.residual_std = float(np.std(self.residuals, ddof=1)) if len(self.residuals) > 1 else 0.0

    def linear_predictor(self, parent_values: dict[str, float]) -> float:
        eta = self.intercept
        for p in self.parents:
            eta += self.coefficients[p] * float(parent_values[p])
        return float(eta)

    def predict_probability(self, parent_values: dict[str, float]) -> float:
        return float(_sigmoid(self.linear_predictor(parent_values)))

    def evaluate(self, parent_values: dict[str, float], noise: float) -> float:
        # Returns bounded Bernoulli probability in (0, 1)
        return self.predict_probability(parent_values)

    def evaluate_batch(self, parent_frame: dict[str, np.ndarray], noise: np.ndarray) -> np.ndarray:
        eta = np.full(len(noise), self.intercept, dtype=float)
        for p in self.parents:
            eta = eta + self.coefficients[p] * np.asarray(parent_frame[p], dtype=float)
        return np.asarray(_sigmoid(eta), dtype=float)

    def abduct_noise(self, observed_value: float, parent_values: dict[str, float]) -> float:
        # Store factual response residual (y - p_factual) for transparent diagnostics;
        # counterfactual prediction uses exact conditional monotonic-logit probability.
        p_factual = self.predict_probability(parent_values)
        return float(observed_value) - p_factual

    def counterfactual_probability(
        self,
        factual_value: float,
        factual_parents: dict[str, float],
        counterfactual_parents: dict[str, float],
    ) -> float:
        """Exact closed-form P(Y' = 1 | Y = y, PA = pa, do(...)) in [0, 1] under monotonic logistic noise."""
        p_f = float(np.clip(self.predict_probability(factual_parents), 1e-9, 1.0 - 1e-9))
        p_c = float(np.clip(self.predict_probability(counterfactual_parents), 1e-9, 1.0 - 1e-9))
        if factual_value >= 0.5:
            if p_c >= p_f:
                return 1.0
            return float(np.clip(p_c / p_f, 0.0, 1.0))
        if p_c <= p_f:
            return 0.0
        return float(np.clip((p_c - p_f) / (1.0 - p_f), 0.0, 1.0))

    def sample_perturbed_copy(self, rng: np.random.Generator) -> LogisticBinaryStructuralEquation:
        """Draw a parameter-perturbed copy from N(beta_hat, Cov_MLE) for parametric uncertainty."""
        clone = LogisticBinaryStructuralEquation(
            variable=self.variable,
            parents=list(self.parents),
            intercept=self.intercept,
            coefficients=dict(self.coefficients),
            residuals=self.residuals.copy(),
            residual_mean=self.residual_mean,
            residual_std=self.residual_std,
            r_squared=self.r_squared,
            sample_size=self.sample_size,
            observed_min=self.observed_min,
            observed_max=self.observed_max,
            observed_p05=self.observed_p05,
            observed_p95=self.observed_p95,
            is_binary_observed=self.is_binary_observed,
            condition_number=self.condition_number,
            param_names=list(self.param_names),
            param_vector=self.param_vector.copy(),
            param_cov=self.param_cov.copy(),
            used_regularized_fallback=self.used_regularized_fallback,
        )
        if len(self.param_vector) == 0 or not np.all(np.isfinite(self.param_cov)):
            return clone
        cov = 0.5 * (self.param_cov + self.param_cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 0.0)
        psd_cov = (eigvecs * eigvals) @ eigvecs.T
        draw = rng.multivariate_normal(self.param_vector, psd_cov)
        clone.intercept = float(draw[0])
        clone.coefficients = {p: float(draw[i + 1]) for i, p in enumerate(self.parents)}
        return clone

    def format_formula(self) -> str:
        terms = [f"{self.intercept:.4f}"]
        for p in self.parents:
            c = self.coefficients[p]
            sign = "+" if c >= 0 else "-"
            terms.append(f"{sign} {abs(c):.4f}*{p}")
        return f"logit(P({self.variable}=1 | PA)) = " + " ".join(terms)

    def to_spec(self) -> StructuralEquationSpec:
        assumptions = [
            f"Logistic Bernoulli structural assignment for binary (0/1) '{self.variable}' given direct parents {self.parents or ['none (root node)']}: P({self.variable}=1 | PA) = sigmoid(eta) strictly bounded in (0, 1).",
            "Individual counterfactuals report exact conditional probabilities in [0, 1] under latent logistic-threshold monotonicity (exogenous noise is set-identified, not point-identified).",
            "Reported r_squared is McFadden pseudo-R-squared (statistical fit only; NOT proof of causal validity).",
        ]
        if self.used_regularized_fallback:
            assumptions.append(
                "Quasi-complete separation detected during MLE Logit fitting; L2-regularized logistic regression fallback was applied."
            )
        return StructuralEquationSpec(
            variable=self.variable,
            parents=list(self.parents),
            equation_type="logistic_structural",
            intercept=round(self.intercept, 6),
            coefficients={k: round(v, 6) for k, v in self.coefficients.items()},
            residual_mean=round(self.residual_mean, 6),
            residual_std=round(self.residual_std, 6),
            r_squared=round(self.r_squared, 6) if self.r_squared is not None else None,
            sample_size=self.sample_size,
            observed_min=round(self.observed_min, 6),
            observed_max=round(self.observed_max, 6),
            observed_p05=round(self.observed_p05, 6),
            observed_p95=round(self.observed_p95, 6),
            is_binary_observed=True,
            condition_number=round(self.condition_number, 2) if self.condition_number is not None else None,
            formula_display=self.format_formula(),
            assumptions=assumptions,
        )


StructuralEquationModel = LinearAdditiveNoiseEquation | LogisticBinaryStructuralEquation
