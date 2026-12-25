"""Authoritative route-level RBAC policy table covering all CIF endpoints (166 existing + Phase 5 & Phase 6 routes).

Default-deny invariant:
  Any route NOT registered in ROUTE_POLICIES is automatically denied (HTTP 403) in RBAC mode,
  and CI test `test_three_role_rbac.py` fails if any OpenAPI route lacks an explicit policy.
"""

from __future__ import annotations

from dataclasses import dataclass

from cif.security.models import Role


@dataclass(frozen=True)
class RoutePolicy:
    """Explicit role policy for a single (HTTP method, route template) pair."""

    allowed_roles: frozenset[Role]
    category: str
    requires_csrf: bool = False
    is_reviewer_compute: bool = False


_ALL_ROLES = frozenset({Role.PUBLIC_VIEWER, Role.USER, Role.REVIEWER, Role.ADMIN})
_AUTH_ALL = frozenset({Role.USER, Role.REVIEWER, Role.ADMIN})
_USER_OR_ADMIN = frozenset({Role.USER, Role.ADMIN})
_ADMIN_ONLY = frozenset({Role.ADMIN})

PUBLIC_STATIC = RoutePolicy(allowed_roles=_ALL_ROLES, category="public_static", requires_csrf=False)
VISIBILITY_READ = RoutePolicy(allowed_roles=_ALL_ROLES, category="visibility_read", requires_csrf=False)
AUTH_READ = RoutePolicy(allowed_roles=_AUTH_ALL, category="visibility_read", requires_csrf=False)
AUTH_STATELESS = RoutePolicy(allowed_roles=_AUTH_ALL, category="reviewer_stateless", requires_csrf=True)
AUTH_DEMO_OR_USER_EXEC = RoutePolicy(
    allowed_roles=_AUTH_ALL,
    category="reviewer_demo_exec",
    requires_csrf=True,
    is_reviewer_compute=True,
)
USER_OR_ADMIN_WRITE = RoutePolicy(allowed_roles=_USER_OR_ADMIN, category="user_workspace_write", requires_csrf=True)
USER_OR_ADMIN_READ = RoutePolicy(allowed_roles=_USER_OR_ADMIN, category="user_workspace_read", requires_csrf=False)
ADMIN_READ = RoutePolicy(allowed_roles=_ADMIN_ONLY, category="admin_only", requires_csrf=False)
ADMIN_WRITE = RoutePolicy(allowed_roles=_ADMIN_ONLY, category="admin_only", requires_csrf=True)
AUTH_PUBLIC_READ = RoutePolicy(allowed_roles=_ALL_ROLES, category="auth", requires_csrf=False)
AUTH_PUBLIC_POST = RoutePolicy(allowed_roles=_ALL_ROLES, category="auth", requires_csrf=False)
AUTH_SESSION_WRITE = RoutePolicy(allowed_roles=_AUTH_ALL, category="auth", requires_csrf=True)
AUTH_SESSION_READ = RoutePolicy(allowed_roles=_AUTH_ALL, category="auth", requires_csrf=False)


ROUTE_POLICIES: dict[tuple[str, str], RoutePolicy] = {
    # ------------------------------------------------------------------
    # Unified Authentication, Registration & Account Recovery (10)
    # ------------------------------------------------------------------
    ("GET", "/api/v1/auth/me"): AUTH_PUBLIC_READ,
    ("POST", "/api/v1/auth/register"): AUTH_PUBLIC_POST,
    ("POST", "/api/v1/auth/login"): AUTH_PUBLIC_POST,
    ("POST", "/api/v1/auth/logout"): AUTH_SESSION_WRITE,
    ("POST", "/api/v1/auth/logout-all"): AUTH_SESSION_WRITE,
    ("POST", "/api/v1/auth/forgot-password"): AUTH_PUBLIC_POST,
    ("POST", "/api/v1/auth/reset-password"): AUTH_PUBLIC_POST,
    ("POST", "/api/v1/auth/change-password"): AUTH_SESSION_WRITE,
    ("GET", "/api/v1/auth/sessions"): AUTH_SESSION_READ,
    ("DELETE", "/api/v1/auth/sessions/{session_id}"): AUTH_SESSION_WRITE,
    # ------------------------------------------------------------------
    # Private User Workspace & Public Showcase (6)
    # ------------------------------------------------------------------
    ("GET", "/api/v1/public/showcase"): PUBLIC_STATIC,
    ("GET", "/api/v1/workspace/summary"): AUTH_SESSION_READ,
    ("POST", "/api/v1/workspace/clone-sample/{dataset_id}"): USER_OR_ADMIN_WRITE,
    ("DELETE", "/api/v1/workspace/datasets/{dataset_id}"): USER_OR_ADMIN_WRITE,
    ("DELETE", "/api/v1/workspace/artifacts/{artifact_type}/{artifact_id}"): USER_OR_ADMIN_WRITE,
    ("DELETE", "/api/v1/workspace/account"): USER_OR_ADMIN_WRITE,
    # ------------------------------------------------------------------
    # Admin Governance (7)
    # ------------------------------------------------------------------
    ("GET", "/api/v1/admin/users"): ADMIN_READ,
    ("POST", "/api/v1/admin/reviewers"): ADMIN_WRITE,
    ("PATCH", "/api/v1/admin/users/{user_id}"): ADMIN_WRITE,
    ("GET", "/api/v1/admin/visibility"): ADMIN_READ,
    ("PUT", "/api/v1/admin/visibility/{artifact_type}/{artifact_id}"): ADMIN_WRITE,
    ("GET", "/api/v1/admin/audit-logs"): ADMIN_READ,
    ("DELETE", "/api/v1/admin/reviewer-sandboxes/{user_id}"): ADMIN_WRITE,
    # ------------------------------------------------------------------
    # System & Health (7)
    # ------------------------------------------------------------------
    ("GET", "/"): PUBLIC_STATIC,
    ("GET", "/health"): PUBLIC_STATIC,
    ("GET", "/health/live"): PUBLIC_STATIC,
    ("GET", "/health/ready"): PUBLIC_STATIC,
    ("GET", "/api/v1/health"): PUBLIC_STATIC,
    ("GET", "/api/v1/health/live"): PUBLIC_STATIC,
    ("GET", "/api/v1/health/ready"): PUBLIC_STATIC,
    # ------------------------------------------------------------------
    # Domain Adapters (2)
    # ------------------------------------------------------------------
    ("GET", "/api/v1/domains"): PUBLIC_STATIC,
    ("GET", "/api/v1/domains/{domain_type}"): PUBLIC_STATIC,
    # ------------------------------------------------------------------
    # Common Data Contracts (3)
    # ------------------------------------------------------------------
    ("GET", "/api/v1/contracts/schemas"): PUBLIC_STATIC,
    ("POST", "/api/v1/contracts/validate/causal-request"): AUTH_STATELESS,
    ("POST", "/api/v1/contracts/validate/decision"): AUTH_STATELESS,
    # ------------------------------------------------------------------
    # Pipeline Architecture (9)
    # ------------------------------------------------------------------
    ("GET", "/api/v1/pipeline/stages"): PUBLIC_STATIC,
    ("GET", "/api/v1/pipeline/workspaces"): PUBLIC_STATIC,
    ("GET", "/api/v1/pipeline/modules"): PUBLIC_STATIC,
    ("GET", "/api/v1/pipeline/modules/{module_id}"): PUBLIC_STATIC,
    ("GET", "/api/v1/pipeline/runs"): VISIBILITY_READ,
    ("GET", "/api/v1/pipeline/status/{dataset_id}"): VISIBILITY_READ,
    ("POST", "/api/v1/pipeline/execute/stage/{stage_number}"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/pipeline/execute/workspace/{workspace_id}"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/pipeline/modules/{module_id}/execute"): ADMIN_WRITE,
    # ------------------------------------------------------------------
    # Dataset Management (17) — Registered Users operate in isolated private workspace
    # ------------------------------------------------------------------
    ("GET", "/api/v1/datasets"): VISIBILITY_READ,
    ("GET", "/api/v1/datasets/{dataset_id}"): VISIBILITY_READ,
    ("GET", "/api/v1/datasets/{dataset_id}/metadata"): VISIBILITY_READ,
    ("GET", "/api/v1/datasets/{dataset_id}/preview"): VISIBILITY_READ,
    ("GET", "/api/v1/datasets/{dataset_id}/quality"): VISIBILITY_READ,
    ("GET", "/api/v1/datasets/{dataset_id}/processed"): VISIBILITY_READ,
    ("GET", "/api/v1/datasets/{dataset_id}/preprocessing/config"): VISIBILITY_READ,
    ("GET", "/api/v1/datasets/{dataset_id}/intelligence"): VISIBILITY_READ,
    ("GET", "/api/v1/datasets/{dataset_id}/intelligence/versions"): VISIBILITY_READ,
    ("GET", "/api/v1/datasets/{dataset_id}/intelligence/domain-comparison"): VISIBILITY_READ,
    ("POST", "/api/v1/datasets/upload"): USER_OR_ADMIN_WRITE,
    ("POST", "/api/v1/datasets/validate"): AUTH_STATELESS,
    ("PUT", "/api/v1/datasets/{dataset_id}/preprocessing/config"): USER_OR_ADMIN_WRITE,
    ("POST", "/api/v1/datasets/{dataset_id}/preprocess"): USER_OR_ADMIN_WRITE,
    ("PUT", "/api/v1/datasets/{dataset_id}/intelligence/overrides"): USER_OR_ADMIN_WRITE,
    ("POST", "/api/v1/datasets/{dataset_id}/intelligence/validate"): AUTH_STATELESS,
    ("POST", "/api/v1/datasets/{dataset_id}/intelligence/extract-domain"): USER_OR_ADMIN_WRITE,
    # ------------------------------------------------------------------
    # Predictive Intelligence Engine (12)
    # ------------------------------------------------------------------
    ("GET", "/api/v1/predictive/algorithms"): PUBLIC_STATIC,
    ("GET", "/api/v1/predictive/configs/{dataset_id}"): VISIBILITY_READ,
    ("GET", "/api/v1/predictive/jobs"): VISIBILITY_READ,
    ("GET", "/api/v1/predictive/jobs/{job_id}"): VISIBILITY_READ,
    ("GET", "/api/v1/predictive/models"): VISIBILITY_READ,
    ("GET", "/api/v1/predictive/models/{model_id}"): VISIBILITY_READ,
    ("GET", "/api/v1/predictive/models/{model_id}/evaluation"): VISIBILITY_READ,
    ("POST", "/api/v1/predictive/validate"): AUTH_STATELESS,
    ("POST", "/api/v1/predictive/models/{model_id}/predict"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/predictive/models/{model_id}/predict/batch"): USER_OR_ADMIN_WRITE,
    ("PUT", "/api/v1/predictive/configs/{dataset_id}"): USER_OR_ADMIN_WRITE,
    ("POST", "/api/v1/predictive/train"): USER_OR_ADMIN_WRITE,
    # ------------------------------------------------------------------
    # Causal Knowledge & Discovery (13)
    # ------------------------------------------------------------------
    ("GET", "/api/v1/causal-discovery/algorithms"): PUBLIC_STATIC,
    ("GET", "/api/v1/causal-discovery/configs/{dataset_id}"): VISIBILITY_READ,
    ("GET", "/api/v1/causal-discovery/graphs/{graph_id}"): VISIBILITY_READ,
    ("GET", "/api/v1/causal-discovery/graphs/{graph_id}/metadata"): VISIBILITY_READ,
    ("GET", "/api/v1/causal-discovery/jobs"): VISIBILITY_READ,
    ("GET", "/api/v1/causal-discovery/jobs/{job_id}"): VISIBILITY_READ,
    ("GET", "/api/v1/causal-discovery/results"): VISIBILITY_READ,
    ("GET", "/api/v1/causal-discovery/results/{result_id}"): VISIBILITY_READ,
    ("POST", "/api/v1/causal-discovery/validate"): AUTH_STATELESS,
    ("POST", "/api/v1/causal-discovery/graphs/validate"): AUTH_STATELESS,
    ("POST", "/api/v1/causal-discovery/run"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/causal-discovery/compare"): AUTH_DEMO_OR_USER_EXEC,
    ("PUT", "/api/v1/causal-discovery/configs/{dataset_id}"): USER_OR_ADMIN_WRITE,
    # ------------------------------------------------------------------
    # Causal Identification (6)
    # ------------------------------------------------------------------
    ("GET", "/api/v1/causal-identification/methods"): PUBLIC_STATIC,
    ("GET", "/api/v1/causal-identification/results"): VISIBILITY_READ,
    ("GET", "/api/v1/causal-identification/results/{identification_id}"): VISIBILITY_READ,
    ("GET", "/api/v1/causal-identification/results/{identification_id}/adjustment-sets"): VISIBILITY_READ,
    ("POST", "/api/v1/causal-identification/validate"): AUTH_STATELESS,
    ("POST", "/api/v1/causal-identification/run"): AUTH_DEMO_OR_USER_EXEC,
    # ------------------------------------------------------------------
    # Causal Effect Estimation (7)
    # ------------------------------------------------------------------
    ("GET", "/api/v1/causal-estimation/estimators"): PUBLIC_STATIC,
    ("GET", "/api/v1/causal-estimation/results"): VISIBILITY_READ,
    ("GET", "/api/v1/causal-estimation/results/{estimation_id}"): VISIBILITY_READ,
    ("GET", "/api/v1/causal-estimation/results/{estimation_id}/diagnostics"): VISIBILITY_READ,
    ("POST", "/api/v1/causal-estimation/validate"): AUTH_STATELESS,
    ("POST", "/api/v1/causal-estimation/run"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/causal-estimation/compare"): AUTH_DEMO_OR_USER_EXEC,
    # ------------------------------------------------------------------
    # Counterfactual & Intervention Engine (13)
    # ------------------------------------------------------------------
    ("GET", "/api/v1/counterfactual/methods"): PUBLIC_STATIC,
    ("GET", "/api/v1/counterfactual/scm"): VISIBILITY_READ,
    ("GET", "/api/v1/counterfactual/scm/{scm_id}"): VISIBILITY_READ,
    ("GET", "/api/v1/counterfactual/scm/{scm_id}/equations"): VISIBILITY_READ,
    ("GET", "/api/v1/counterfactual/runs"): VISIBILITY_READ,
    ("GET", "/api/v1/counterfactual/runs/{run_id}"): VISIBILITY_READ,
    ("GET", "/api/v1/counterfactual/runs/{run_id}/diagnostics"): VISIBILITY_READ,
    ("POST", "/api/v1/counterfactual/scm/validate"): AUTH_STATELESS,
    ("POST", "/api/v1/counterfactual/interventions/validate"): AUTH_STATELESS,
    ("POST", "/api/v1/counterfactual/scm/fit"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/counterfactual/interventions/run"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/counterfactual/interventions/compare"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/counterfactual/counterfactuals/run"): AUTH_DEMO_OR_USER_EXEC,
    # ------------------------------------------------------------------
    # Explainability Engine (15)
    # ------------------------------------------------------------------
    ("GET", "/api/v1/explainability/methods"): PUBLIC_STATIC,
    ("GET", "/api/v1/explainability/results"): VISIBILITY_READ,
    ("GET", "/api/v1/explainability/results/{explanation_id}"): VISIBILITY_READ,
    ("GET", "/api/v1/explainability/results/{explanation_id}/diagnostics"): VISIBILITY_READ,
    ("POST", "/api/v1/explainability/validate"): AUTH_STATELESS,
    ("POST", "/api/v1/explainability/predictive/global"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/explainability/predictive/local"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/explainability/predictive/compare"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/explainability/causal/graph"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/explainability/causal/identification"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/explainability/causal/effect"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/explainability/causal/mediation"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/explainability/causal/pathways"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/explainability/intervention"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/explainability/counterfactual"): AUTH_DEMO_OR_USER_EXEC,
    # ------------------------------------------------------------------
    # Reliability & Uncertainty Evaluation (13)
    # ------------------------------------------------------------------
    ("GET", "/api/v1/reliability/methods"): PUBLIC_STATIC,
    ("GET", "/api/v1/reliability/results"): VISIBILITY_READ,
    ("GET", "/api/v1/reliability/results/{reliability_id}"): VISIBILITY_READ,
    ("GET", "/api/v1/reliability/results/{reliability_id}/diagnostics"): VISIBILITY_READ,
    ("POST", "/api/v1/reliability/validate"): AUTH_STATELESS,
    ("POST", "/api/v1/reliability/evaluate"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/reliability/predictive/evaluate"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/reliability/predictive/calibration"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/reliability/predictive/uncertainty"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/reliability/causal/evaluate"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/reliability/scm/evaluate"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/reliability/counterfactual/evaluate"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/reliability/distribution-shift/evaluate"): AUTH_DEMO_OR_USER_EXEC,
    # ------------------------------------------------------------------
    # Evidence & Robustness Check (18)
    # ------------------------------------------------------------------
    ("GET", "/api/v1/evidence/methods"): PUBLIC_STATIC,
    ("GET", "/api/v1/evidence/results"): VISIBILITY_READ,
    ("GET", "/api/v1/evidence/results/{evidence_id}"): VISIBILITY_READ,
    ("GET", "/api/v1/evidence/results/{evidence_id}/diagnostics"): VISIBILITY_READ,
    ("POST", "/api/v1/evidence/validate"): AUTH_STATELESS,
    ("POST", "/api/v1/evidence/evaluate"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/evidence/refutation/random-common-cause"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/evidence/refutation/placebo-treatment"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/evidence/refutation/placebo-outcome"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/evidence/refutation/subsample"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/evidence/refutation/bootstrap"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/evidence/sensitivity/unmeasured-confounding"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/evidence/sensitivity/e-value"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/evidence/sensitivity/rosenbaum"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/evidence/robustness/graph"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/evidence/robustness/adjustment-sets"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/evidence/robustness/estimators"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/evidence/robustness/specification"): AUTH_DEMO_OR_USER_EXEC,
    # ------------------------------------------------------------------
    # Decision Intelligence (8)
    # ------------------------------------------------------------------
    ("GET", "/api/v1/decisions/methods"): PUBLIC_STATIC,
    ("GET", "/api/v1/decisions/results"): VISIBILITY_READ,
    ("GET", "/api/v1/decisions/results/{decision_id}"): VISIBILITY_READ,
    ("GET", "/api/v1/decisions/results/{decision_id}/diagnostics"): VISIBILITY_READ,
    ("POST", "/api/v1/decisions/validate"): AUTH_STATELESS,
    ("POST", "/api/v1/decisions/evaluate"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/decisions/compare"): AUTH_DEMO_OR_USER_EXEC,
    ("POST", "/api/v1/decisions/optimize"): AUTH_DEMO_OR_USER_EXEC,
    # ------------------------------------------------------------------
    # Abstention & Safety Gates (5)
    # ------------------------------------------------------------------
    ("GET", "/api/v1/abstention/gates"): PUBLIC_STATIC,
    ("GET", "/api/v1/abstention/results"): VISIBILITY_READ,
    ("GET", "/api/v1/abstention/results/{abstention_id}"): VISIBILITY_READ,
    ("GET", "/api/v1/abstention/results/{abstention_id}/evidence-requests"): VISIBILITY_READ,
    ("POST", "/api/v1/abstention/evaluate"): AUTH_DEMO_OR_USER_EXEC,
    # ------------------------------------------------------------------
    # Explainable Recommendations (5)
    # ------------------------------------------------------------------
    ("GET", "/api/v1/recommendations/results"): VISIBILITY_READ,
    ("GET", "/api/v1/recommendations/results/{recommendation_id}"): VISIBILITY_READ,
    ("GET", "/api/v1/recommendations/results/{recommendation_id}/explanation"): VISIBILITY_READ,
    ("POST", "/api/v1/recommendations/validate"): AUTH_STATELESS,
    ("POST", "/api/v1/recommendations/generate"): AUTH_DEMO_OR_USER_EXEC,
    # ------------------------------------------------------------------
    # Human Feedback & Monitoring (11) — Users scoped strictly to own private workspace
    # ------------------------------------------------------------------
    ("GET", "/api/v1/monitoring/alerts"): AUTH_READ,
    ("GET", "/api/v1/monitoring/alerts/{alert_id}"): AUTH_READ,
    ("GET", "/api/v1/monitoring/decisions"): VISIBILITY_READ,
    ("GET", "/api/v1/monitoring/decisions/{decision_id}/audit"): VISIBILITY_READ,
    ("GET", "/api/v1/monitoring/events"): AUTH_READ,
    ("GET", "/api/v1/monitoring/feedback"): AUTH_READ,
    ("GET", "/api/v1/monitoring/feedback/{feedback_id}"): AUTH_READ,
    ("POST", "/api/v1/monitoring/feedback"): USER_OR_ADMIN_WRITE,
    ("POST", "/api/v1/monitoring/outcomes"): USER_OR_ADMIN_WRITE,
    ("POST", "/api/v1/monitoring/monitor"): USER_OR_ADMIN_WRITE,
    ("POST", "/api/v1/monitoring/reassess"): USER_OR_ADMIN_WRITE,
    # ------------------------------------------------------------------
    # Experiment Management (3) — Users register strictly in own private workspace
    # ------------------------------------------------------------------
    ("GET", "/api/v1/experiments"): VISIBILITY_READ,
    ("GET", "/api/v1/experiments/{experiment_id}"): VISIBILITY_READ,
    ("POST", "/api/v1/experiments"): USER_OR_ADMIN_WRITE,
}


def resolve_route_policy(method: str, route_template: str) -> RoutePolicy | None:
    """Return the explicit RoutePolicy for (method, route_template), or None (fail-closed)."""
    return ROUTE_POLICIES.get((method.upper(), route_template))
