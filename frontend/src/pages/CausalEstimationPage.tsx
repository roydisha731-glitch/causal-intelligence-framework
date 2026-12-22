import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  GitCompare,
  History,
  Play,
  Scale,
  ShieldAlert,
  XCircle,
} from 'lucide-react';
import { AdaptiveGuidanceBanner } from '../components/AdaptiveGuidanceBanner';
import { PlotlyChart } from '../components/PlotlyChart';
import {
  cifApi,
  extractValidationReportFromError,
  formatApiError,
} from '../services/api';
import type {
  DatasetMetadata,
  DiscoveryResultRecord,
  EstimationComparisonReport,
  EstimationConfig,
  EstimationResultRecord,
  EstimationValidationReport,
  EstimatorDescriptor,
  EstimatorId,
  IdentificationResultRecord,
  IdentificationRevalidationSummary,
  MissingDataPolicy,
  NuisanceModelType,
  Stage7EligibilityStatus,
} from '../types/cif';

const BASELINE_PREFIXES = ['baseline_', 'pre_', 'initial_', 'prior_', 'birth_'];
const TREATMENT_TOKENS = ['treatment', 'intervention', 'exposure', 'medication', 'therapy'];
const POST_PROCESS_TOKENS = ['adherence', 'compliance', 'followup', 'follow_up', 'post_'];
const POST_OUTCOME_TOKENS = [
  'readmission',
  'recovery',
  'outcome',
  'mortality',
  'death',
  'discharge',
  'relapse',
];
const NON_NUMERIC_FEATURE_TYPES = new Set(['categorical', 'identifier', 'text', 'datetime']);

const ESTIMATOR_CATALOG: Array<{
  id: EstimatorId;
  label: string;
  requiresBinary: boolean;
}> = [
  { id: 'doubly_robust_aipw', label: 'Doubly Robust Estimation (AIPW)', requiresBinary: true },
  {
    id: 'outcome_regression_g_computation',
    label: 'Outcome Regression / G-Computation',
    requiresBinary: true,
  },
  { id: 'iptw', label: 'Inverse Probability of Treatment Weighting (IPTW)', requiresBinary: true },
  { id: 'propensity_score_matching', label: 'Propensity Score Matching', requiresBinary: true },
  {
    id: 'linear_adjustment',
    label: 'Linear Adjustment (OLS with HC3 SEs)',
    requiresBinary: false,
  },
];

function formatIdentificationMethodLabel(method: IdentificationResultRecord['method']): string {
  if (method === 'frontdoor') return 'Frontdoor criterion';
  if (method === 'instrumental_variable') return 'Instrumental Variable (2SLS)';
  return 'Backdoor criterion';
}

const IMMUTABLE_DEMOGRAPHICS = new Set([
  'age',
  'sex',
  'gender',
  'race',
  'ethnicity',
  'genetic_profile',
  'date_of_birth',
]);

function isBaselineNamed(name: string): boolean {
  const low = name.toLowerCase();
  return BASELINE_PREFIXES.some((p) => low.startsWith(p));
}
function isTreatmentNamed(name: string): boolean {
  const low = name.toLowerCase();
  return TREATMENT_TOKENS.some((t) => low.includes(t));
}
function isPostProcessNamed(name: string): boolean {
  const low = name.toLowerCase();
  return POST_PROCESS_TOKENS.some((t) => low.includes(t));
}
function isPostOutcomeNamed(name: string): boolean {
  const low = name.toLowerCase();
  return POST_OUTCOME_TOKENS.some((t) => low.includes(t));
}

function evaluateIdentificationEligibility(
  ident: IdentificationResultRecord,
  datasets: DatasetMetadata[],
  discoveryResults: DiscoveryResultRecord[]
): IdentificationRevalidationSummary {
  // Prefer authoritative live backend revalidation when present
  if (ident.current_revalidation) {
    return ident.current_revalidation;
  }

  const ownershipViolations: string[] = [];
  const temporalViolations: string[] = [];
  const adjustmentViolations: string[] = [];
  const otherReasons: string[] = [];

  const matchedDataset = datasets.find((d) => d.dataset_id === ident.dataset_id) ?? null;
  if (datasets.length > 0 && !matchedDataset) {
    ownershipViolations.push(
      `Dataset '${ident.dataset_id}' referenced by '${ident.identification_id}' is not registered.`
    );
  }

  const matchedDisc = discoveryResults.find((r) => r.graph_id === ident.graph_id) ?? null;
  const graph = matchedDisc?.candidate_graph ?? ident.query?.inline_graph ?? null;

  if (graph && graph.dataset_id && graph.dataset_id !== ident.dataset_id) {
    ownershipViolations.push(
      `Candidate graph '${graph.graph_id}' belongs to dataset '${graph.dataset_id}', which does not match identification dataset '${ident.dataset_id}'.`
    );
  }

  const missingGraph = !graph && discoveryResults.length > 0;

  // Check temporal & immutable contradictions
  if (IMMUTABLE_DEMOGRAPHICS.has(ident.outcome.toLowerCase())) {
    temporalViolations.push(
      `Outcome variable '${ident.outcome}' is an immutable baseline attribute and cannot be modeled as a causal effect of '${ident.treatment}'.`
    );
  }
  if (IMMUTABLE_DEMOGRAPHICS.has(ident.treatment.toLowerCase())) {
    temporalViolations.push(
      `Treatment variable '${ident.treatment}' is an immutable/prohibited attribute and cannot serve as a manipulable treatment.`
    );
  }

  if (graph) {
    const nodeMap = new Map(graph.nodes.map((n) => [n.node_id, n]));
    for (const edge of graph.edges) {
      if (edge.edge_type !== 'directed') continue;
      const src = edge.source;
      const tgt = edge.target;
      const srcTier = nodeMap.get(src)?.temporal_tier;
      const tgtTier = nodeMap.get(tgt)?.temporal_tier;
      if (srcTier !== null && srcTier !== undefined && tgtTier !== null && tgtTier !== undefined && srcTier > tgtTier) {
        temporalViolations.push(
          `Directed edge '${src} -> ${tgt}' violates temporal tiers (tier ${srcTier} -> tier ${tgtTier}).`
        );
      }
      if (IMMUTABLE_DEMOGRAPHICS.has(tgt.toLowerCase()) && !IMMUTABLE_DEMOGRAPHICS.has(src.toLowerCase())) {
        temporalViolations.push(
          `Directed edge '${src} -> ${tgt}' models immutable baseline attribute '${tgt}' as an effect of '${src}'.`
        );
      }
      if (isBaselineNamed(tgt) && (isTreatmentNamed(src) || isPostProcessNamed(src) || isPostOutcomeNamed(src))) {
        temporalViolations.push(
          `Directed edge '${src} -> ${tgt}' points from a treatment/post-treatment/outcome variable into baseline covariate '${tgt}'.`
        );
      }
      if (isTreatmentNamed(tgt) && (isPostProcessNamed(src) || isPostOutcomeNamed(src))) {
        temporalViolations.push(
          `Directed edge '${src} -> ${tgt}' points from post-treatment/outcome variable '${src}' into treatment '${tgt}'.`
        );
      }
    }
  }

  // Check adjustment-set validity (treatment exclusion & post-treatment/outcome covariates)
  const adjVars = ident.recommended_adjustment_set ?? [];
  if (ident.method === 'backdoor' && ident.is_identifiable) {
    const descendants = new Set<string>();
    if (graph) {
      const adjList = new Map<string, string[]>();
      for (const edge of graph.edges) {
        if (edge.edge_type === 'directed') {
          const list = adjList.get(edge.source) ?? [];
          list.push(edge.target);
          adjList.set(edge.source, list);
        }
      }
      const queue = [ident.treatment];
      while (queue.length > 0) {
        const cur = queue.shift()!;
        for (const nxt of adjList.get(cur) ?? []) {
          if (!descendants.has(nxt)) {
            descendants.add(nxt);
            queue.push(nxt);
          }
        }
      }
    }

    for (const v of adjVars) {
      if (v === ident.treatment) {
        adjustmentViolations.push(
          `Invalid adjustment set: treatment variable '${ident.treatment}' must not be included in its own adjustment set.`
        );
      } else if (v === ident.outcome) {
        adjustmentViolations.push(
          `Invalid adjustment set: outcome variable '${ident.outcome}' must not be included in the adjustment set.`
        );
      } else if (descendants.has(v)) {
        adjustmentViolations.push(
          `Invalid adjustment set: '${v}' is a graphical descendant of treatment '${ident.treatment}' (post-treatment mediator/outcome).`
        );
      } else if (isPostProcessNamed(v) || isPostOutcomeNamed(v)) {
        adjustmentViolations.push(
          `Invalid adjustment set: '${v}' is a post-treatment / outcome variable and cannot be used as a baseline confounder.`
        );
      } else if (isBaselineNamed(ident.treatment) && isTreatmentNamed(v)) {
        adjustmentViolations.push(
          `Invalid adjustment set: '${v}' is temporally downstream of baseline variable '${ident.treatment}'.`
        );
      }
    }
  }

  if (!ident.is_identifiable) {
    otherReasons.push(
      `Stage 6 identification '${ident.identification_id}' is NOT identifiable (${ident.status}).`
    );
  } else if (ident.method !== 'backdoor') {
    otherReasons.push(
      `Method '${ident.method}' is unsupported by Stage 7 backdoor baseline estimators.`
    );
  }

  let eligibility_status: Stage7EligibilityStatus;
  let status_label: string;
  const reasons = [...ownershipViolations, ...temporalViolations, ...adjustmentViolations];

  if (ownershipViolations.length > 0) {
    eligibility_status = 'rejected_dataset_graph_mismatch';
    status_label = 'Rejected: dataset/graph mismatch';
  } else if (temporalViolations.length > 0) {
    eligibility_status = 'rejected_temporal_violation';
    status_label = 'Rejected: temporal violation';
  } else if (adjustmentViolations.length > 0) {
    eligibility_status = 'rejected_invalid_adjustment_set';
    status_label = 'Rejected: invalid adjustment set';
  } else if (missingGraph) {
    eligibility_status = 'requires_revalidation';
    status_label = 'Requires revalidation';
    reasons.push(
      `Candidate graph '${ident.graph_id}' is not available to revalidate against current temporal safeguards. Re-run Stage 4/6.`
    );
  } else if (!ident.is_identifiable) {
    eligibility_status = 'rejected_not_identifiable';
    status_label = 'Not identifiable';
  } else if (ident.method !== 'backdoor') {
    eligibility_status = 'rejected_unsupported_method';
    status_label = 'Unsupported identification method';
  } else {
    eligibility_status = 'validated_and_eligible';
    status_label = 'Validated and eligible';
  }

  reasons.push(...otherReasons);

  return {
    eligibility_status,
    eligible_for_estimation: eligibility_status === 'validated_and_eligible',
    status_label,
    reasons,
    temporal_violations: temporalViolations,
    adjustment_set_violations: adjustmentViolations,
    ownership_violations: ownershipViolations,
    validated_against_current_rules: !missingGraph,
  };
}

interface CausalEstimationPageProps {
  identifications: IdentificationResultRecord[];
  estimators: EstimatorDescriptor[];
  results: EstimationResultRecord[];
  onEstimationCompleted: (record: EstimationResultRecord) => Promise<void>;
  datasets?: DatasetMetadata[];
  discoveryResults?: DiscoveryResultRecord[];
  preferredIdentificationId?: string | null;
  onRefreshIdentifications?: () => Promise<void>;
  onNavigateToIdentification?: () => void;
}

type EstTab = 'configure' | 'results' | 'compare' | 'history';

export function CausalEstimationPage({
  identifications,
  estimators,
  results,
  onEstimationCompleted,
  datasets = [],
  discoveryResults = [],
  preferredIdentificationId = null,
  onRefreshIdentifications,
  onNavigateToIdentification,
}: CausalEstimationPageProps) {
  const [activeTab, setActiveTab] = useState<EstTab>('configure');

  const eligibilityById = useMemo(() => {
    const map = new Map<string, IdentificationRevalidationSummary>();
    for (const rec of identifications) {
      map.set(
        rec.identification_id,
        evaluateIdentificationEligibility(rec, datasets, discoveryResults)
      );
    }
    return map;
  }, [identifications, datasets, discoveryResults]);

  const pickDefaultIdentId = (list: IdentificationResultRecord[]): string => {
    if (preferredIdentificationId && list.some((i) => i.identification_id === preferredIdentificationId)) {
      return preferredIdentificationId;
    }
    const latestValidated = [...list]
      .reverse()
      .find(
        (i) =>
          evaluateIdentificationEligibility(i, datasets, discoveryResults).eligible_for_estimation
      );
    return (
      latestValidated?.identification_id ??
      list[list.length - 1]?.identification_id ??
      ''
    );
  };

  const [identificationId, setIdentificationId] = useState<string>(() =>
    pickDefaultIdentId(identifications)
  );
  const [estimator, setEstimator] = useState<EstimatorId>('doubly_robust_aipw');
  const [selectionRationale, setSelectionRationale] = useState<string>('');
  const [outcomeModel, setOutcomeModel] = useState<string>('');
  const [propensityModel, setPropensityModel] = useState<NuisanceModelType>('logistic_regression');
  const [useCrossFitting, setUseCrossFitting] = useState<boolean>(false);
  const [clipMin, setClipMin] = useState<number>(0.01);
  const [clipMax, setClipMax] = useState<number>(0.99);
  const [strictPositivity, setStrictPositivity] = useState<boolean>(true);
  const [caliperStd, setCaliperStd] = useState<number>(0.2);
  const [includeInteractions, setIncludeInteractions] = useState<boolean>(false);
  const [bootstrapReplicates, setBootstrapReplicates] = useState<number>(100);
  const [missingPolicy, setMissingPolicy] = useState<MissingDataPolicy>('fail_on_missing');
  const [randomSeed, setRandomSeed] = useState<number>(42);

  const [validating, setValidating] = useState(false);
  const [running, setRunning] = useState(false);
  const [validationReport, setValidationReport] = useState<EstimationValidationReport | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [noticeMsg, setNoticeMsg] = useState<string | null>(null);

  const [selectedEstId, setSelectedEstId] = useState<string | null>(
    results[results.length - 1]?.estimation_id ?? null
  );
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [comparison, setComparison] = useState<EstimationComparisonReport | null>(null);
  const [comparing, setComparing] = useState(false);

  const selectedIdent =
    identifications.find((i) => i.identification_id === identificationId) ??
    identifications[identifications.length - 1] ??
    null;
  const activeEstimatorDesc =
    estimators.find((e) => e.estimator_id === estimator) ?? estimators[0] ?? null;
  const activeResult =
    results.find((r) => r.estimation_id === selectedEstId) ?? results[results.length - 1] ?? null;

  useEffect(() => {
    if (
      preferredIdentificationId &&
      identifications.some((i) => i.identification_id === preferredIdentificationId)
    ) {
      setIdentificationId(preferredIdentificationId);
      return;
    }
    if (
      identifications.length > 0 &&
      (!identificationId || !identifications.some((i) => i.identification_id === identificationId))
    ) {
      const latestValidated = [...identifications]
        .reverse()
        .find((i) => eligibilityById.get(i.identification_id)?.eligible_for_estimation);
      setIdentificationId(
        latestValidated?.identification_id ??
          identifications[identifications.length - 1].identification_id
      );
    }
  }, [identifications, identificationId, preferredIdentificationId, eligibilityById]);

  useEffect(() => {
    setValidationReport(null);
    setErrorMsg(null);
    setNoticeMsg(null);
  }, [selectedIdent?.identification_id, estimator]);

  const selectedEligibility: IdentificationRevalidationSummary | null = selectedIdent
    ? (eligibilityById.get(selectedIdent.identification_id) ??
      evaluateIdentificationEligibility(selectedIdent, datasets, discoveryResults))
    : null;

  const selectedTreatmentDataType = selectedIdent
    ? datasets
        .find((d) => d.dataset_id === selectedIdent.dataset_id)
        ?.features.find((f) => f.name === selectedIdent.treatment)?.data_type ?? null
    : null;
  const treatmentIsNonNumeric = Boolean(
    selectedTreatmentDataType && NON_NUMERIC_FEATURE_TYPES.has(selectedTreatmentDataType)
  );
  const treatmentIsNonBinaryNumeric = Boolean(
    selectedTreatmentDataType &&
      selectedTreatmentDataType !== 'binary' &&
      !treatmentIsNonNumeric
  );
  const identificationEligible = Boolean(
    selectedIdent &&
      selectedEligibility?.eligible_for_estimation &&
      selectedIdent.is_identifiable &&
      selectedIdent.method === 'backdoor'
  );
  const binaryRequiredEstimatorSelected = estimator !== 'linear_adjustment';
  const treatmentTypeMismatch = Boolean(
    selectedIdent &&
      selectedTreatmentDataType &&
      (treatmentIsNonNumeric || (treatmentIsNonBinaryNumeric && binaryRequiredEstimatorSelected))
  );

  // Separate refusal & blocking reasons into 3 explicit categories:
  // 1) Identification Failure, 2) Graph Ambiguity, 3) Estimator Incompatibility
  const blockingReasons = useMemo(() => {
    const identificationFailure: string[] = [];
    const graphAmbiguity: string[] = [];
    const estimatorIncompatibility: string[] = [];

    if (!selectedIdent || !selectedEligibility) {
      return { identificationFailure, graphAmbiguity, estimatorIncompatibility };
    }

    const pushUnique = (target: string[], msg: string) => {
      const cleaned = msg.trim();
      if (cleaned && !target.includes(cleaned)) target.push(cleaned);
    };

    // 1. Graph ambiguity (CPDAG / undirected / unresolved orientations)
    if (selectedEligibility.graph_ambiguity_reasons?.length) {
      for (const r of selectedEligibility.graph_ambiguity_reasons) pushUnique(graphAmbiguity, r);
    } else if (
      !selectedIdent.graph_is_fully_directed ||
      selectedIdent.graph_structure_type !== 'dag' ||
      selectedIdent.cpdag_orientation_summary?.has_unresolved_orientations
    ) {
      const cpdag = selectedIdent.cpdag_orientation_summary;
      if (cpdag?.explanation) {
        pushUnique(graphAmbiguity, cpdag.explanation);
      } else {
        const unresolvedCount = cpdag?.unresolved_edge_count;
        pushUnique(
          graphAmbiguity,
          `Candidate graph '${selectedIdent.graph_id}' is ambiguous (${selectedIdent.graph_structure_type}${
            unresolvedCount ? `, ${unresolvedCount} unresolved edge(s)` : ''
          }). CIF never silently orients undirected CPDAG edges into a DAG.`
        );
      }
    }

    // 2. Identification failure (not identifiable OR revalidation rejection)
    if (!selectedIdent.is_identifiable) {
      pushUnique(
        identificationFailure,
        `Selected identification (${selectedIdent.identification_id}) is NOT identifiable (${selectedIdent.status}). Stage 7 refuses to produce an estimate.`
      );
      for (const expl of selectedIdent.failure_explanations ?? []) {
        if (!graphAmbiguity.includes(expl.trim())) {
          pushUnique(identificationFailure, expl);
        }
      }
      if (selectedEligibility.identification_failure_reasons?.length) {
        for (const r of selectedEligibility.identification_failure_reasons) {
          if (!r.includes('did NOT identify') && !graphAmbiguity.includes(r.trim())) {
            pushUnique(identificationFailure, r);
          }
        }
      }
    }

    if (
      !selectedEligibility.eligible_for_estimation &&
      selectedEligibility.eligibility_status !== 'rejected_not_identifiable' &&
      selectedEligibility.eligibility_status !== 'rejected_unsupported_method'
    ) {
      for (const r of selectedEligibility.reasons) {
        if (!graphAmbiguity.includes(r.trim())) {
          pushUnique(identificationFailure, r);
        }
      }
    }

    // 3. Estimator incompatibility (frontdoor / 2SLS backdoor-only limit OR treatment type vs estimator)
    if (selectedIdent.method !== 'backdoor') {
      const methodLabel = formatIdentificationMethodLabel(selectedIdent.method);
      pushUnique(
        estimatorIncompatibility,
        `Stage 6 identification (${selectedIdent.identification_id}) used ${methodLabel} (${selectedIdent.method}). The current Stage 7 implementation supports backdoor covariate adjustment only; frontdoor and 2SLS instrumental-variable structural estimators are not yet implemented.`
      );
    }

    if (selectedTreatmentDataType && treatmentIsNonNumeric) {
      pushUnique(
        estimatorIncompatibility,
        `Treatment variable '${selectedIdent.treatment}' has non-numeric type '${selectedTreatmentDataType}'. None of the Stage 7 estimators accept raw non-numeric treatment values; CIF will NOT silently encode categorical strings.`
      );
    } else if (treatmentIsNonBinaryNumeric && binaryRequiredEstimatorSelected) {
      const guidance = identificationEligible
        ? `Select 'linear_adjustment' (OLS with HC3 SEs) for a genuinely continuous treatment, or re-run Stage 6 with your intended binary 0/1 treatment column.`
        : `Changing the estimator cannot resolve the upstream Stage 6 identification failure above.`;
      pushUnique(
        estimatorIncompatibility,
        `Treatment variable '${selectedIdent.treatment}' in ${selectedIdent.identification_id} is ${selectedTreatmentDataType}, not binary 0/1. Estimator '${estimator}' requires binary 0/1 treatment values and will NOT silently binarize or round. ${guidance}`
      );
    }

    return { identificationFailure, graphAmbiguity, estimatorIncompatibility };
  }, [
    selectedIdent,
    selectedEligibility,
    selectedTreatmentDataType,
    treatmentIsNonNumeric,
    treatmentIsNonBinaryNumeric,
    binaryRequiredEstimatorSelected,
    identificationEligible,
    estimator,
  ]);

  const hasBlockingReasons =
    blockingReasons.identificationFailure.length > 0 ||
    blockingReasons.graphAmbiguity.length > 0 ||
    blockingReasons.estimatorIncompatibility.length > 0;

  const estimationActionsBlocked = !identificationEligible || treatmentIsNonNumeric;
  const canRunEstimation = Boolean(identificationEligible && !treatmentTypeMismatch);
  const canValidateEstimation = Boolean(identificationEligible && !treatmentTypeMismatch);

  const supportedEstimators = useMemo(() => {
    if (!identificationEligible || treatmentIsNonNumeric) return [];
    if (treatmentIsNonBinaryNumeric) {
      return ESTIMATOR_CATALOG.filter((e) => !e.requiresBinary);
    }
    return ESTIMATOR_CATALOG;
  }, [identificationEligible, treatmentIsNonNumeric, treatmentIsNonBinaryNumeric]);

  const unsupportedEstimators = useMemo(() => {
    const supportedIds = new Set(supportedEstimators.map((e) => e.id));
    return ESTIMATOR_CATALOG.filter((e) => !supportedIds.has(e.id));
  }, [supportedEstimators]);

  const buildConfig = (): EstimationConfig => ({
    identification_id: selectedIdent?.identification_id ?? '',
    estimator,
    estimator_selection_rationale: selectionRationale.trim(),
    estimand_type: selectedIdent?.estimand_type ?? 'ATE',
    outcome_model: outcomeModel ? (outcomeModel as NuisanceModelType) : null,
    propensity_model: propensityModel,
    use_cross_fitting: useCrossFitting,
    n_folds: 3,
    propensity_clip_min: Number(clipMin),
    propensity_clip_max: Number(clipMax),
    strict_positivity_refusal: strictPositivity,
    max_outside_support_fraction: 0.5,
    max_extreme_weight_fraction: 0.35,
    matching_k_neighbors: 1,
    matching_caliper_std: Number(caliperStd),
    matching_with_replacement: true,
    include_treatment_covariate_interactions: includeInteractions,
    confidence_level: 0.95,
    bootstrap_replicates: Number(bootstrapReplicates),
    missing_data_policy: missingPolicy,
    random_seed: Number(randomSeed),
    notes: '',
  });

  const handleValidate = async () => {
    if (!selectedIdent) {
      setErrorMsg('Select a validated Stage 6 identification result before validating estimation.');
      return;
    }
    if (!canValidateEstimation) {
      setNoticeMsg(null);
      setErrorMsg(
        'Estimation validation is disabled until Stage 6 identification is validated, uses backdoor adjustment, and has a compatible estimator.'
      );
      return;
    }
    setValidating(true);
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      const rep = await cifApi.validateEstimationConfig(buildConfig());
      setValidationReport(rep);
    } catch (err) {
      setNoticeMsg(null);
      const embedded = extractValidationReportFromError<EstimationValidationReport>(err);
      if (embedded) setValidationReport(embedded);
      setErrorMsg(formatApiError(err, 'Validation request failed.'));
    } finally {
      setValidating(false);
    }
  };

  const handleRun = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedIdent) {
      setErrorMsg('Select a validated Stage 6 identification result before running estimation.');
      return;
    }
    if (selectedEligibility && !selectedEligibility.eligible_for_estimation) {
      setNoticeMsg(null);
      setErrorMsg(
        `${selectedEligibility.status_label}: ${selectedEligibility.reasons.join(' | ')}`
      );
      return;
    }
    setRunning(true);
    setErrorMsg(null);
    setNoticeMsg(null);
    setValidationReport(null);
    try {
      const rec = await cifApi.runCausalEstimation(buildConfig());
      setSelectedEstId(rec.estimation_id);
      await onEstimationCompleted(rec);
      setNoticeMsg(
        rec.status === 'estimated_under_assumptions'
          ? `Estimation complete (${rec.estimation_id}): ATE=${rec.ate.estimate?.toFixed(4) ?? '—'} [${rec.ate.ci_lower?.toFixed(4) ?? '—'}, ${rec.ate.ci_upper?.toFixed(4) ?? '—'}] under declared assumptions.`
          : `Estimation refused (${rec.estimation_id}): ${rec.refusal_reason ?? rec.status}`
      );
    } catch (err) {
      setNoticeMsg(null);
      const embedded = extractValidationReportFromError<EstimationValidationReport>(err);
      if (embedded) setValidationReport(embedded);
      setErrorMsg(formatApiError(err, 'Causal effect estimation failed.'));
    } finally {
      setRunning(false);
    }
  };

  const handleCompare = async () => {
    if (compareIds.length < 2) return;
    setComparing(true);
    setErrorMsg(null);
    try {
      const report = await cifApi.compareEstimationResults(compareIds);
      setComparison(report);
    } catch (err) {
      setErrorMsg(formatApiError(err, 'Comparison failed.'));
    } finally {
      setComparing(false);
    }
  };

  return (
    <>
      <div className="cif-page-header">
        <div>
          <h2>Causal Effect Estimation Workspace</h2>
          <p>
            Estimate ATE and ATT strictly conditioned on a verified causal identification result,
            with covariate balance, propensity overlap, weight/ESS diagnostics, and refusal
            safeguards.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
          <span className="cif-badge cif-badge-amber">Observational Estimates ≠ Experimental Proof</span>
        </div>
      </div>

      <div className="cif-banner cif-banner-warning">
        <ShieldAlert size={20} style={{ color: '#fbbf24', flexShrink: 0, marginTop: 2 }} />
        <div>
          <strong>Scientific Integrity Notice:</strong> A statistically significant estimate or
          narrow confidence interval does <strong>not</strong> prove causality or validate
          identification assumptions. CIF refuses to estimate effects for unidentified queries or
          severe positivity violations.
        </div>
      </div>

      <AdaptiveGuidanceBanner
        datasetId={selectedIdent?.dataset_id ?? datasets[0]?.dataset_id}
        workspaceId="effect_counterfactuals"
      />

      <div className="cif-tabs" role="tablist" aria-label="Causal Effect Estimation Sections">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'configure'}
          className={`cif-tab-btn ${activeTab === 'configure' ? 'active' : ''}`}
          onClick={() => setActiveTab('configure')}
        >
          <Scale size={15} /> Configure Estimator
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'results'}
          className={`cif-tab-btn ${activeTab === 'results' ? 'active' : ''}`}
          onClick={() => setActiveTab('results')}
        >
          <BarChart3 size={15} /> Effect &amp; Diagnostics
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'compare'}
          className={`cif-tab-btn ${activeTab === 'compare' ? 'active' : ''}`}
          onClick={() => setActiveTab('compare')}
        >
          <GitCompare size={15} /> Estimator Comparison
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'history'}
          className={`cif-tab-btn ${activeTab === 'history' ? 'active' : ''}`}
          onClick={() => setActiveTab('history')}
        >
          <History size={15} /> Estimation History ({results.length})
        </button>
      </div>

      {activeTab === 'configure' && (
        <div className="cif-datasets-layout">
          <div className="cif-card">
            <h3>Estimator Configuration</h3>
            {identifications.length === 0 ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem', margin: 0 }}>
                  No Stage 6 identification results exist yet. Run{' '}
                  <strong>Causal Identification</strong> first before estimating causal effects.
                </p>
                {discoveryResults.length > 0 && (
                  <p style={{ color: 'var(--text-muted)', fontSize: '0.84rem', margin: 0 }}>
                    {discoveryResults.length} candidate causal graph(s) are registered (latest:{' '}
                    <span className="cif-mono">
                      {discoveryResults[discoveryResults.length - 1].graph_id}
                    </span>{' '}
                    on{' '}
                    <span className="cif-mono">
                      {discoveryResults[discoveryResults.length - 1].dataset_id}
                    </span>
                    ). A discovered graph is not automatically identified; run formal Stage 6
                    identification to verify an adjustment set before unlocking ATE, ATT, and AIPW.
                  </p>
                )}
                {(onNavigateToIdentification || onRefreshIdentifications) && (
                  <div className="cif-form-actions">
                    {onNavigateToIdentification && (
                      <button
                        type="button"
                        className="cif-btn"
                        onClick={onNavigateToIdentification}
                      >
                        Open Causal Identification (Stage 6)
                      </button>
                    )}
                    {onRefreshIdentifications && (
                      <button
                        type="button"
                        className="cif-btn cif-btn-secondary"
                        onClick={() => void onRefreshIdentifications()}
                      >
                        Refresh Stage 6 Results
                      </button>
                    )}
                  </div>
                )}
              </div>
            ) : (
              <form className="cif-form" onSubmit={handleRun} noValidate>
                <div className="cif-field">
                  <label htmlFor="est-ident">Stage 6 Identification Result</label>
                  <select
                    id="est-ident"
                    className="cif-select cif-mono"
                    value={selectedIdent?.identification_id ?? ''}
                    onChange={(e) => setIdentificationId(e.target.value)}
                  >
                    {identifications.map((idRec) => {
                      const reval =
                        eligibilityById.get(idRec.identification_id) ??
                        evaluateIdentificationEligibility(idRec, datasets, discoveryResults);
                      return (
                        <option key={idRec.identification_id} value={idRec.identification_id}>
                          {idRec.identification_id} — {idRec.treatment} → {idRec.outcome} [
                          {reval.status_label} · {idRec.method}]
                        </option>
                      );
                    })}
                  </select>
                </div>

                {selectedIdent && selectedEligibility && (
                  <div
                    style={{
                      display: 'flex',
                      gap: '0.45rem',
                      flexWrap: 'wrap',
                      fontSize: '0.78rem',
                    }}
                  >
                    <span
                      className={`cif-badge ${
                        selectedEligibility.eligible_for_estimation
                          ? 'cif-badge-emerald'
                          : selectedEligibility.eligibility_status === 'requires_revalidation'
                            ? 'cif-badge-amber'
                            : 'cif-badge-rose'
                      }`}
                    >
                      {selectedEligibility.status_label}
                    </span>
                    <span className="cif-badge cif-mono">
                      Dataset: {selectedIdent.dataset_id} ({selectedIdent.dataset_version})
                    </span>
                    <span className="cif-badge cif-mono">Graph: {selectedIdent.graph_id}</span>
                    <span className="cif-badge cif-mono">
                      Treatment: {selectedIdent.treatment}
                      {selectedTreatmentDataType ? ` (${selectedTreatmentDataType})` : ''}
                    </span>
                    <span className="cif-badge cif-mono">Outcome: {selectedIdent.outcome}</span>
                    <span className="cif-badge cif-mono">
                      {selectedEligibility.eligible_for_estimation
                        ? 'Validated Adj Set'
                        : 'Historical Candidate Adj'}
                      : [{selectedIdent.recommended_adjustment_set?.join(', ') || 'empty'}]
                    </span>
                  </div>
                )}

                {selectedIdent && selectedEligibility && hasBlockingReasons && (
                  <div className="cif-banner cif-banner-error" role="alert" style={{ alignItems: 'flex-start' }}>
                    <XCircle size={18} style={{ color: '#fb7185', flexShrink: 0, marginTop: 2 }} />
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem', width: '100%' }}>
                      <div>
                        <strong>
                          {selectedEligibility.eligible_for_estimation
                            ? 'Estimator Compatibility Check Required'
                            : `${selectedEligibility.status_label} (${selectedIdent.identification_id})`}
                        </strong>
                        {!selectedEligibility.eligible_for_estimation && (
                          <>
                            {' '}
                            — Historical record preserved read-only for audit provenance. All Stage
                            7 estimation actions are disabled.
                          </>
                        )}
                      </div>

                      {blockingReasons.identificationFailure.length > 0 && (
                        <div>
                          <div className="cif-kpi-label" style={{ marginBottom: '0.2rem' }}>
                            Identification Failure
                          </div>
                          <ul className="cif-list" style={{ marginTop: 0, marginBottom: '0.25rem' }}>
                            {blockingReasons.identificationFailure.map((reason) => (
                              <li key={reason}>{reason}</li>
                            ))}
                          </ul>
                          <div style={{ fontSize: '0.8rem', opacity: 0.92 }}>
                            Changing the Stage 7 estimator cannot resolve an unidentified causal
                            query or structural/temporal violation. Re-specify the causal graph or
                            assumptions in Stages 4–6.
                          </div>
                        </div>
                      )}

                      {blockingReasons.graphAmbiguity.length > 0 && (
                        <div>
                          <div className="cif-kpi-label" style={{ marginBottom: '0.2rem' }}>
                            Graph Ambiguity
                          </div>
                          <ul className="cif-list" style={{ marginTop: 0, marginBottom: 0 }}>
                            {blockingReasons.graphAmbiguity.map((reason) => (
                              <li key={reason}>{reason}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      {blockingReasons.estimatorIncompatibility.length > 0 && (
                        <div>
                          <div className="cif-kpi-label" style={{ marginBottom: '0.2rem' }}>
                            Estimator Incompatibility
                          </div>
                          <ul className="cif-list" style={{ marginTop: 0, marginBottom: 0 }}>
                            {blockingReasons.estimatorIncompatibility.map((reason) => (
                              <li key={reason}>{reason}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      {!selectedEligibility.eligible_for_estimation && onNavigateToIdentification && (
                        <div>
                          <button
                            type="button"
                            className="cif-btn cif-btn-secondary"
                            style={{ padding: '0.24rem 0.65rem', fontSize: '0.76rem' }}
                            onClick={onNavigateToIdentification}
                          >
                            Open Causal Identification (Stage 6) to Re-Identify
                          </button>
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {selectedIdent && selectedEligibility && (
                  <div
                    className="cif-form-section"
                    aria-label="Treatment and Estimator Compatibility"
                    style={{ padding: '0.75rem 0.9rem' }}
                  >
                    <h4 className="cif-form-section-title" style={{ marginBottom: '0.45rem' }}>
                      Treatment Data Type &amp; Estimator Compatibility
                    </h4>
                    <div
                      style={{
                        display: 'flex',
                        flexWrap: 'wrap',
                        gap: '0.45rem',
                        marginBottom: '0.5rem',
                        fontSize: '0.78rem',
                      }}
                    >
                      <span className="cif-badge cif-mono">
                        Treatment: {selectedIdent.treatment} · Type:{' '}
                        {selectedTreatmentDataType
                          ? selectedTreatmentDataType === 'binary'
                            ? 'binary (0/1)'
                            : selectedTreatmentDataType
                          : 'unverified (validated on backend)'}
                      </span>
                      <span className="cif-badge cif-mono">
                        Criterion: {formatIdentificationMethodLabel(selectedIdent.method)}
                      </span>
                    </div>

                    {!identificationEligible ? (
                      <p style={{ margin: 0, fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                        <strong>Executable Stage 7 estimators:</strong> None —{' '}
                        {selectedIdent.method !== 'backdoor'
                          ? `Stage 7 currently supports backdoor covariate adjustment only (${formatIdentificationMethodLabel(selectedIdent.method)} structural estimators are not implemented).`
                          : 'this Stage 6 result is not validly identified for estimation. No estimator selection can overcome an unidentified query.'}
                      </p>
                    ) : treatmentIsNonNumeric ? (
                      <p style={{ margin: 0, fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                        <strong>Executable Stage 7 estimators:</strong> None — treatment type{' '}
                        <span className="cif-mono">{selectedTreatmentDataType}</span> is non-numeric.
                        Explicitly encode treatment in Stage 2 first.
                      </p>
                    ) : treatmentIsNonBinaryNumeric ? (
                      <div style={{ fontSize: '0.82rem', display: 'flex', flexDirection: 'column', gap: '0.25rem' }}>
                        <div>
                          <strong>Supported for continuous treatment:</strong>{' '}
                          <span className="cif-mono">Linear Adjustment (OLS with HC3 SEs)</span>{' '}
                          (estimates linear per-unit marginal effect under linearity).
                        </div>
                        <div style={{ color: 'var(--text-muted)' }}>
                          <strong>Binary-only (0/1 required — not executable):</strong>{' '}
                          {unsupportedEstimators.map((e) => e.label).join(', ')}.
                        </div>
                      </div>
                    ) : (
                      <div style={{ fontSize: '0.82rem' }}>
                        <strong>Supported for binary 0/1 treatment:</strong>{' '}
                        {supportedEstimators.map((e) => e.label).join(', ')}.
                      </div>
                    )}
                  </div>
                )}

                <div className="cif-form-row-2">
                  <div className="cif-field">
                    <label htmlFor="est-estimator">Causal Effect Estimator</label>
                    <select
                      id="est-estimator"
                      className="cif-select"
                      value={estimator}
                      disabled={estimationActionsBlocked || running || validating}
                      onChange={(e) => setEstimator(e.target.value as EstimatorId)}
                    >
                      {supportedEstimators.length > 0 && (
                        <optgroup
                          label={
                            treatmentIsNonBinaryNumeric
                              ? 'Supported for continuous treatment'
                              : 'Supported estimators'
                          }
                        >
                          {supportedEstimators.map((opt) => (
                            <option key={opt.id} value={opt.id}>
                              {opt.label}
                            </option>
                          ))}
                        </optgroup>
                      )}
                      {unsupportedEstimators.length > 0 && (
                        <optgroup
                          label={
                            !identificationEligible
                              ? 'Not executable (Stage 6 identification required)'
                              : treatmentIsNonBinaryNumeric
                                ? 'Binary 0/1 only (not executable for continuous treatment)'
                                : 'Not executable for current treatment type'
                          }
                        >
                          {unsupportedEstimators.map((opt) => (
                            <option key={opt.id} value={opt.id} disabled>
                              {opt.label} —{' '}
                              {!identificationEligible
                                ? 'Not executable'
                                : opt.requiresBinary
                                  ? 'Binary 0/1 only'
                                  : 'Unsupported'}
                            </option>
                          ))}
                        </optgroup>
                      )}
                    </select>
                  </div>

                  <div className="cif-field">
                    <label htmlFor="est-missing">Missing Data Policy</label>
                    <select
                      id="est-missing"
                      className="cif-select cif-mono"
                      value={missingPolicy}
                      disabled={estimationActionsBlocked || running || validating}
                      onChange={(e) => setMissingPolicy(e.target.value as MissingDataPolicy)}
                    >
                      <option value="fail_on_missing">fail_on_missing (Strict)</option>
                      <option value="complete_case_explicit">complete_case_explicit</option>
                    </select>
                  </div>
                </div>

                <div className="cif-field">
                  <label htmlFor="est-rationale">Estimator Selection Rationale</label>
                  <input
                    id="est-rationale"
                    className="cif-input"
                    placeholder="Document why this estimator is appropriate for the query and overlap profile..."
                    value={selectionRationale}
                    onChange={(e) => setSelectionRationale(e.target.value)}
                  />
                </div>

                <div className="cif-form-row-2">
                  <div className="cif-field">
                    <label htmlFor="est-prop-model">Propensity Score Model</label>
                    <select
                      id="est-prop-model"
                      className="cif-select cif-mono"
                      value={propensityModel}
                      onChange={(e) => setPropensityModel(e.target.value as NuisanceModelType)}
                    >
                      <option value="logistic_regression">logistic_regression</option>
                      <option value="random_forest">random_forest</option>
                      <option value="gradient_boosting">gradient_boosting</option>
                    </select>
                  </div>

                  <div className="cif-field">
                    <label htmlFor="est-out-model">Outcome Model (G-Comp / AIPW)</label>
                    <select
                      id="est-out-model"
                      className="cif-select cif-mono"
                      value={outcomeModel}
                      onChange={(e) => setOutcomeModel(e.target.value)}
                    >
                      <option value="">Auto (Ridge for continuous / Logistic for binary)</option>
                      <option value="ridge">ridge</option>
                      <option value="linear_regression">linear_regression</option>
                      <option value="logistic_regression">logistic_regression</option>
                      <option value="random_forest">random_forest</option>
                      <option value="gradient_boosting">gradient_boosting</option>
                    </select>
                  </div>
                </div>

                <div className="cif-causal-features-grid">
                  <div className="cif-field">
                    <label htmlFor="est-clip-min">Propensity Clip Min</label>
                    <input
                      id="est-clip-min"
                      type="number"
                      step="0.001"
                      min="0.001"
                      max="0.2"
                      className="cif-input cif-mono"
                      value={clipMin}
                      onChange={(e) => setClipMin(Number(e.target.value))}
                    />
                  </div>
                  <div className="cif-field">
                    <label htmlFor="est-clip-max">Propensity Clip Max</label>
                    <input
                      id="est-clip-max"
                      type="number"
                      step="0.001"
                      min="0.8"
                      max="0.999"
                      className="cif-input cif-mono"
                      value={clipMax}
                      onChange={(e) => setClipMax(Number(e.target.value))}
                    />
                  </div>
                  <div className="cif-field">
                    <label htmlFor="est-boot">Bootstrap Replicates</label>
                    <input
                      id="est-boot"
                      type="number"
                      min="20"
                      max="500"
                      className="cif-input cif-mono"
                      value={bootstrapReplicates}
                      onChange={(e) => setBootstrapReplicates(Number(e.target.value))}
                    />
                  </div>
                </div>

                <div className="cif-form-row-2">
                  <div className="cif-field">
                    <label htmlFor="est-caliper">Matching Caliper (Logit SD)</label>
                    <input
                      id="est-caliper"
                      type="number"
                      step="0.05"
                      min="0.05"
                      max="3"
                      className="cif-input cif-mono"
                      value={caliperStd}
                      onChange={(e) => setCaliperStd(Number(e.target.value))}
                    />
                  </div>
                  <div className="cif-field">
                    <label htmlFor="est-seed">Random Seed</label>
                    <input
                      id="est-seed"
                      type="number"
                      min="0"
                      className="cif-input cif-mono"
                      value={randomSeed}
                      onChange={(e) => setRandomSeed(Number(e.target.value))}
                    />
                  </div>
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
                  <label className="cif-checkbox-row">
                    <input
                      type="checkbox"
                      checked={strictPositivity}
                      onChange={(e) => setStrictPositivity(e.target.checked)}
                    />
                    Refuse estimation on severe positivity / overlap or extreme-weight violations
                  </label>
                  {estimator === 'doubly_robust_aipw' && (
                    <label className="cif-checkbox-row">
                      <input
                        type="checkbox"
                        checked={useCrossFitting}
                        onChange={(e) => setUseCrossFitting(e.target.checked)}
                      />
                      Enable 3-fold cross-fitting for AIPW nuisance models
                    </label>
                  )}
                  {estimator === 'linear_adjustment' && (
                    <label className="cif-checkbox-row">
                      <input
                        type="checkbox"
                        checked={includeInteractions}
                        onChange={(e) => setIncludeInteractions(e.target.checked)}
                      />
                      Include centered T × (X - X̄) interaction terms (allows ATE ≠ ATT)
                    </label>
                  )}
                </div>

                <div className="cif-form-actions">
                  <button
                    type="submit"
                    className="cif-btn"
                    disabled={running || validating || !canRunEstimation}
                  >
                    <Play size={15} /> {running ? 'Estimating...' : 'Run Causal Effect Estimation'}
                  </button>
                  <button
                    type="button"
                    className="cif-btn cif-btn-secondary"
                    disabled={validating || running || !canValidateEstimation}
                    onClick={handleValidate}
                  >
                    {validating ? 'Validating...' : 'Validate Estimation Config'}
                  </button>
                </div>
              </form>
            )}

            {errorMsg && (
              <div className="cif-banner cif-banner-error" role="alert" style={{ marginTop: '1rem' }}>
                <AlertTriangle size={18} style={{ color: '#fb7185', flexShrink: 0 }} />
                <span>{errorMsg}</span>
              </div>
            )}

            {validationReport && !errorMsg && (
              <div
                className={`cif-banner ${validationReport.valid ? '' : 'cif-banner-error'}`}
                role={validationReport.valid ? 'status' : 'alert'}
                style={{ marginTop: '1rem' }}
              >
                {validationReport.valid ? (
                  <CheckCircle2 size={18} style={{ color: '#34d399', flexShrink: 0 }} />
                ) : (
                  <AlertTriangle size={18} style={{ color: '#fb7185', flexShrink: 0 }} />
                )}
                <div>
                  <strong>
                    {validationReport.valid
                      ? `Estimation configuration validated (${validationReport.sample_size} usable rows).`
                      : `Estimation configuration blocked (${validationReport.eligibility_status ?? 'invalid'}):`}
                  </strong>
                  {validationReport.errors.length > 0 && (
                    <ul className="cif-list" style={{ marginTop: '0.35rem', marginBottom: 0 }}>
                      {validationReport.errors.map((e) => (
                        <li key={e}>{e}</li>
                      ))}
                    </ul>
                  )}
                  {validationReport.warnings.length > 0 && (
                    <ul className="cif-list" style={{ marginTop: '0.35rem', marginBottom: 0 }}>
                      {validationReport.warnings.map((w) => (
                        <li key={w}>{w}</li>
                      ))}
                    </ul>
                  )}
                </div>
              </div>
            )}

            {noticeMsg && (
              <div className="cif-banner" style={{ marginTop: '1rem' }}>
                <CheckCircle2 size={18} style={{ color: '#34d399', flexShrink: 0 }} />
                <div>
                  <strong>{noticeMsg}</strong>{' '}
                  <button
                    type="button"
                    className="cif-btn cif-btn-secondary"
                    style={{ padding: '0.22rem 0.6rem', fontSize: '0.76rem', marginLeft: '0.4rem' }}
                    onClick={() => setActiveTab('results')}
                  >
                    Inspect Effect &amp; Diagnostics
                  </button>
                </div>
              </div>
            )}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.15rem' }}>
            {activeEstimatorDesc && (
              <div className="cif-card">
                <h3>{activeEstimatorDesc.display_name}</h3>
                <div className="cif-mono" style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginBottom: '0.6rem' }}>
                  Family: {activeEstimatorDesc.family} · Stack:{' '}
                  {activeEstimatorDesc.library_stack.join(', ')}
                </div>
                <div className="cif-kpi-label">Statistical Assumptions</div>
                <ul className="cif-list">
                  {activeEstimatorDesc.statistical_assumptions.map((a) => (
                    <li key={a}>{a}</li>
                  ))}
                </ul>
                <div className="cif-kpi-label" style={{ marginTop: '0.8rem' }}>
                  Known Limitations
                </div>
                <ul className="cif-list">
                  {activeEstimatorDesc.known_limitations.map((l) => (
                    <li key={l}>{l}</li>
                  ))}
                </ul>
              </div>
            )}

            {validationReport && (
              <div className="cif-card">
                <h3>Pre-Estimation Validation</h3>
                <span
                  className={`cif-badge ${
                    validationReport.valid ? 'cif-badge-emerald' : 'cif-badge-rose'
                  }`}
                >
                  {validationReport.valid ? 'Ready to Estimate' : 'Blocked / Invalid'}
                </span>
                <div className="cif-mono" style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 6 }}>
                  n={validationReport.sample_size} · treated={validationReport.treated_count ?? '—'}{' '}
                  · control={validationReport.control_count ?? '—'}
                </div>
                {validationReport.errors.length > 0 && (
                  <ul className="cif-list" style={{ color: '#fda4af' }}>
                    {validationReport.errors.map((e) => (
                      <li key={e}>{e}</li>
                    ))}
                  </ul>
                )}
                {validationReport.warnings.length > 0 && (
                  <ul className="cif-list" style={{ color: '#fcd34d' }}>
                    {validationReport.warnings.map((w) => (
                      <li key={w}>{w}</li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {activeTab === 'results' && (
        <>
          {!activeResult ? (
            <div className="cif-card">
              <p style={{ color: 'var(--text-muted)', margin: 0 }}>
                No causal effect estimation result recorded yet. Run an estimator first (no
                fabricated causal estimates are displayed).
              </p>
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1.15rem' }}>
              <div className="cif-card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.75rem' }}>
                  <div>
                    <h3 style={{ margin: 0 }}>
                      {activeResult.estimator_display_name} — {activeResult.treatment} →{' '}
                      {activeResult.outcome}
                    </h3>
                    <div className="cif-mono" style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 4 }}>
                      est={activeResult.estimation_id} · ident={activeResult.identification_id} ·
                      graph={activeResult.graph_id} ({activeResult.graph_structure_type}) · adj=[
                      {activeResult.adjustment_set.join(', ') || '∅'}]
                    </div>
                  </div>
                  <span
                    className={`cif-badge ${
                      activeResult.status === 'estimated_under_assumptions'
                        ? 'cif-badge-emerald'
                        : 'cif-badge-rose'
                    }`}
                  >
                    {activeResult.status}
                  </span>
                </div>
                {activeResult.refusal_reason && (
                  <div className="cif-banner cif-banner-error" style={{ marginTop: '0.75rem' }}>
                    <XCircle size={18} style={{ color: '#fb7185', flexShrink: 0 }} />
                    <span>
                      <strong>Refused:</strong> {activeResult.refusal_reason}
                    </span>
                  </div>
                )}
                <p style={{ fontSize: '0.84rem', color: '#fcd34d', marginBottom: 0, marginTop: '0.75rem' }}>
                  {activeResult.epistemic_disclaimer}
                </p>
              </div>

              <div className="cif-grid cif-grid-3">
                <div className="cif-card">
                  <div className="cif-kpi-label">Average Treatment Effect (ATE)</div>
                  <div className="cif-kpi-value">
                    {activeResult.ate.estimate !== null
                      ? activeResult.ate.estimate.toFixed(4)
                      : 'Unavailable'}
                  </div>
                  <div className="cif-kpi-sub cif-mono">
                    SE: {activeResult.ate.standard_error?.toFixed(4) ?? '—'} ·{' '}
                    {Math.round(activeResult.ate.confidence_level * 100)}% CI: [
                    {activeResult.ate.ci_lower?.toFixed(4) ?? '—'},{' '}
                    {activeResult.ate.ci_upper?.toFixed(4) ?? '—'}]
                  </div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: 4 }}>
                    Method: {activeResult.ate.ci_method}
                  </div>
                </div>

                <div className="cif-card">
                  <div className="cif-kpi-label">Effect on the Treated (ATT)</div>
                  <div className="cif-kpi-value">
                    {activeResult.att.estimate !== null
                      ? activeResult.att.estimate.toFixed(4)
                      : 'Unavailable'}
                  </div>
                  <div className="cif-kpi-sub cif-mono">
                    SE: {activeResult.att.standard_error?.toFixed(4) ?? '—'} · CI: [
                    {activeResult.att.ci_lower?.toFixed(4) ?? '—'},{' '}
                    {activeResult.att.ci_upper?.toFixed(4) ?? '—'}]
                  </div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: 4 }}>
                    {activeResult.att.unavailable_reason ?? `Method: ${activeResult.att.ci_method}`}
                  </div>
                </div>

                <div className="cif-card">
                  <div className="cif-kpi-label">Sample &amp; Effective Sample Size</div>
                  <div className="cif-kpi-value">
                    n = {activeResult.diagnostics.sample_size}
                  </div>
                  <div className="cif-kpi-sub cif-mono">
                    Treated: {activeResult.diagnostics.treated_count ?? '—'} · Control:{' '}
                    {activeResult.diagnostics.control_count ?? '—'} · ESS:{' '}
                    {activeResult.diagnostics.effective_sample_size?.toFixed(1) ?? '—'}
                  </div>
                </div>
              </div>

              <div className="cif-datasets-layout">
                <div className="cif-card">
                  <h3>Covariate Balance (Standardized Mean Differences)</h3>
                  {activeResult.diagnostics.covariate_balance.length === 0 ? (
                    <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
                      No binary covariate balance metrics applicable (empty adjustment set or
                      continuous treatment).
                    </p>
                  ) : (
                    <>
                      <div style={{ marginBottom: '0.75rem' }}>
                        <PlotlyChart
                          title="Covariate Balance (|SMD| Before vs After Adjustment)"
                          data={[
                            {
                              type: 'bar',
                              name: '|SMD| Before Adjustment',
                              x: activeResult.diagnostics.covariate_balance.map((b) => b.covariate),
                              y: activeResult.diagnostics.covariate_balance.map((b) =>
                                Math.abs(b.smd_before ?? 0)
                              ),
                              marker: { color: '#f59e0b' },
                            },
                            {
                              type: 'bar',
                              name: '|SMD| After Adjustment',
                              x: activeResult.diagnostics.covariate_balance.map((b) => b.covariate),
                              y: activeResult.diagnostics.covariate_balance.map((b) =>
                                b.smd_after !== null ? Math.abs(b.smd_after) : 0
                              ),
                              marker: { color: '#10b981' },
                            },
                          ]}
                          layout={{
                            barmode: 'group',
                            height: 240,
                            margin: { t: 24, r: 16, b: 40, l: 45 },
                            yaxis: { title: { text: '|SMD| (Target <= 0.10)' } },
                            shapes: [
                              {
                                type: 'line',
                                xref: 'paper',
                                x0: 0,
                                x1: 1,
                                y0: 0.1,
                                y1: 0.1,
                                line: { color: '#59171B', dash: 'dash', width: 1.5 },
                              },
                            ],
                          }}
                        />
                      </div>
                      <div className="cif-table-wrap">
                        <table className="cif-table">
                          <thead>
                            <tr>
                              <th>Covariate</th>
                              <th>SMD Before</th>
                              <th>SMD After</th>
                              <th>Balanced (|SMD| ≤ 0.1)</th>
                            </tr>
                          </thead>
                          <tbody>
                            {activeResult.diagnostics.covariate_balance.map((b) => (
                              <tr key={b.covariate}>
                                <td className="cif-mono">{b.covariate}</td>
                                <td className="cif-mono">{b.smd_before?.toFixed(4) ?? '—'}</td>
                                <td className="cif-mono">{b.smd_after?.toFixed(4) ?? 'N/A'}</td>
                                <td>
                                  {b.balanced_after === null ? (
                                    <span className="cif-badge cif-badge-blue">Unweighted</span>
                                  ) : (
                                    <span
                                      className={`cif-badge ${
                                        b.balanced_after ? 'cif-badge-emerald' : 'cif-badge-amber'
                                      }`}
                                    >
                                      {b.balanced_after ? 'Balanced' : 'Imbalanced'}
                                    </span>
                                  )}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </>
                  )}
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', gap: '1.15rem' }}>
                  <div className="cif-card">
                    <h3>Positivity, Overlap &amp; Weight Diagnostics</h3>
                    {activeResult.diagnostics.propensity_overlap.applicable && (
                      <div className="cif-mono" style={{ fontSize: '0.8rem', lineHeight: 1.7 }}>
                        <div>
                          <strong>Positivity Adequate:</strong>{' '}
                          {String(activeResult.diagnostics.propensity_overlap.positivity_adequate)}
                        </div>
                        <div>
                          <strong>Propensity Range:</strong> [
                          {activeResult.diagnostics.propensity_overlap.propensity_min},{' '}
                          {activeResult.diagnostics.propensity_overlap.propensity_max}]
                        </div>
                        <div>
                          <strong>Outside Common Support:</strong>{' '}
                          {((activeResult.diagnostics.propensity_overlap.share_outside_common_support ?? 0) * 100).toFixed(1)}%
                        </div>
                      </div>
                    )}
                    {activeResult.diagnostics.weight_diagnostics.applicable && (
                      <div className="cif-mono" style={{ fontSize: '0.8rem', lineHeight: 1.7, marginTop: 8 }}>
                        <div>
                          <strong>Weights Stable:</strong>{' '}
                          {String(activeResult.diagnostics.weight_diagnostics.weights_stable)}
                        </div>
                        <div>
                          <strong>Max Weight / P99:</strong>{' '}
                          {activeResult.diagnostics.weight_diagnostics.weight_max} /{' '}
                          {activeResult.diagnostics.weight_diagnostics.weight_p99}
                        </div>
                        <div>
                          <strong>Extreme Weights (&gt;20):</strong>{' '}
                          {activeResult.diagnostics.weight_diagnostics.extreme_weight_count} ·{' '}
                          <strong>Kish ESS:</strong>{' '}
                          {activeResult.diagnostics.weight_diagnostics.effective_sample_size_total}
                        </div>
                      </div>
                    )}
                  </div>

                  <div className="cif-card">
                    <h3>4-Way Uncertainty &amp; Assumption Summary</h3>
                    <ul className="cif-list">
                      <li>
                        <strong>Statistical:</strong>{' '}
                        {activeResult.uncertainty_breakdown.statistical_uncertainty_note}
                      </li>
                      <li>
                        <strong>Model:</strong>{' '}
                        {activeResult.uncertainty_breakdown.model_uncertainty_note}
                      </li>
                      <li>
                        <strong>Identification:</strong>{' '}
                        {activeResult.uncertainty_breakdown.identification_uncertainty_note}
                      </li>
                      <li>
                        <strong>Narrow CI Caveat:</strong>{' '}
                        {activeResult.uncertainty_breakdown.narrow_ci_caveat}
                      </li>
                    </ul>
                  </div>
                </div>
              </div>
            </div>
          )}
        </>
      )}

      {activeTab === 'compare' && (
        <div className="cif-card">
          <h3>Compare Causal Estimators (Specification Sensitivity)</h3>
          {results.length < 2 ? (
            <p style={{ color: 'var(--text-muted)', marginBottom: 0 }}>
              Run at least 2 estimators (e.g., AIPW, G-Computation, IPTW, Linear Adjustment) to
              compare point estimates, CI overlap, and balance.
            </p>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
              <div className="cif-chip-selector">
                {results.map((r) => {
                  const selected = compareIds.includes(r.estimation_id);
                  return (
                    <button
                      key={r.estimation_id}
                      type="button"
                      className={`cif-chip-toggle ${selected ? 'selected' : ''}`}
                      onClick={() =>
                        setCompareIds((prev) =>
                          prev.includes(r.estimation_id)
                            ? prev.filter((id) => id !== r.estimation_id)
                            : [...prev, r.estimation_id]
                        )
                      }
                    >
                      {selected ? '✓ ' : ''}
                      {r.estimation_id} ({r.estimator})
                    </button>
                  );
                })}
              </div>
              <button
                type="button"
                className="cif-btn"
                style={{ width: 'fit-content' }}
                disabled={compareIds.length < 2 || comparing}
                onClick={handleCompare}
              >
                <GitCompare size={15} /> {comparing ? 'Comparing...' : 'Compare Selected Estimators'}
              </button>

              {comparison && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
                  <div className="cif-grid cif-grid-3">
                    <div className="cif-card">
                      <div className="cif-kpi-label">ATE Spread (Max - Min)</div>
                      <div className="cif-kpi-value">{comparison.ate_spread?.toFixed(4) ?? '—'}</div>
                    </div>
                    <div className="cif-card">
                      <div className="cif-kpi-label">All ATE CIs Overlap</div>
                      <div className="cif-kpi-value">
                        {comparison.all_ate_cis_overlap === null
                          ? '—'
                          : comparison.all_ate_cis_overlap
                            ? 'Yes'
                            : 'No'}
                      </div>
                    </div>
                    <div className="cif-card">
                      <div className="cif-kpi-label">Sign Consistent</div>
                      <div className="cif-kpi-value">
                        {comparison.sign_consistent === null
                          ? '—'
                          : comparison.sign_consistent
                            ? 'Yes'
                            : 'No'}
                      </div>
                    </div>
                  </div>
                  <p style={{ color: '#fbbf24', fontSize: '0.84rem', margin: 0 }}>
                    {comparison.interpretation_note}
                  </p>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {activeTab === 'history' && (
        <div className="cif-card">
          <h3>Causal Effect Estimation History ({results.length})</h3>
          {results.length === 0 ? (
            <p style={{ color: 'var(--text-muted)', marginBottom: 0 }}>
              No estimation runs recorded yet.
            </p>
          ) : (
            <div className="cif-table-wrap">
              <table className="cif-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Estimator</th>
                    <th>Query</th>
                    <th>Status</th>
                    <th>ATE (95% CI)</th>
                    <th>ATT</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {results.map((r) => (
                    <tr key={r.estimation_id}>
                      <td className="cif-mono">{r.estimation_id}</td>
                      <td>{r.estimator_display_name}</td>
                      <td className="cif-mono">
                        {r.treatment} → {r.outcome}
                      </td>
                      <td>
                        <span
                          className={`cif-badge ${
                            r.status === 'estimated_under_assumptions'
                              ? 'cif-badge-emerald'
                              : 'cif-badge-rose'
                          }`}
                        >
                          {r.status}
                        </span>
                      </td>
                      <td className="cif-mono">
                        {r.ate.estimate !== null
                          ? `${r.ate.estimate.toFixed(3)} [${r.ate.ci_lower?.toFixed(3) ?? '—'}, ${r.ate.ci_upper?.toFixed(3) ?? '—'}]`
                          : 'Refused / N/A'}
                      </td>
                      <td className="cif-mono">
                        {r.att.estimate !== null ? r.att.estimate.toFixed(3) : '—'}
                      </td>
                      <td>
                        <button
                          type="button"
                          className="cif-btn cif-btn-secondary"
                          style={{ padding: '0.28rem 0.55rem', fontSize: '0.75rem' }}
                          onClick={() => {
                            setSelectedEstId(r.estimation_id);
                            setActiveTab('results');
                          }}
                        >
                          Inspect
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </>
  );
}
