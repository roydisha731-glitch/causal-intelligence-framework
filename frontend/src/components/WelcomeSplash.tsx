import {
  Component,
  type ErrorInfo,
  type ReactNode,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { createPortal } from 'react-dom';
import { ArrowRight, X } from 'lucide-react';
import { CifAnimatedLogoSvg } from './CifAnimatedLogo';

export const WELCOME_SEQUENCE = ['Data', 'Inference', 'Causality', 'Trust', 'Impact'] as const;

export interface WelcomeSplashProps {
  onComplete: () => void;
  onBeginExit?: () => void;
  onStepChange?: (stepIndex: number) => void;
  onError?: (error: Error) => void;
  /** When true, App renders the single persistent CIF logo over this stage anchor */
  externalLogoManaged?: boolean;
  durationMs?: number;
  forceReducedMotion?: boolean;
}

const EXIT_TRANSITION_MS = 340;

export function detectReducedMotion(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false;
  }
  try {
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  } catch {
    return false;
  }
}

function WelcomeSplashInner({
  onComplete,
  onBeginExit,
  onStepChange,
  externalLogoManaged = false,
  durationMs = 2600,
  forceReducedMotion,
}: WelcomeSplashProps) {
  const reducedMotion = useMemo(
    () => (forceReducedMotion !== undefined ? forceReducedMotion : detectReducedMotion()),
    [forceReducedMotion]
  );

  const [activeIndex, setActiveIndex] = useState<number>(
    reducedMotion ? WELCOME_SEQUENCE.length - 1 : 0
  );
  const [exiting, setExiting] = useState(false);

  const onCompleteRef = useRef(onComplete);
  onCompleteRef.current = onComplete;

  const onBeginExitRef = useRef(onBeginExit);
  onBeginExitRef.current = onBeginExit;

  const onStepChangeRef = useRef(onStepChange);
  onStepChangeRef.current = onStepChange;

  const completedRef = useRef(false);
  const exitingRef = useRef(false);
  const exitTimerRef = useRef<number | null>(null);
  const skipButtonRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    onStepChangeRef.current?.(activeIndex);
  }, [activeIndex]);

  const dismiss = useCallback(
    (immediate = false) => {
      if (completedRef.current) return;

      if (immediate || reducedMotion) {
        if (exitTimerRef.current !== null) {
          window.clearTimeout(exitTimerRef.current);
          exitTimerRef.current = null;
        }
        completedRef.current = true;
        exitingRef.current = false;
        onBeginExitRef.current?.();
        onCompleteRef.current();
        return;
      }

      if (exitingRef.current) return;
      exitingRef.current = true;
      setExiting(true);
      onBeginExitRef.current?.();
      exitTimerRef.current = window.setTimeout(() => {
        exitTimerRef.current = null;
        if (!completedRef.current) {
          completedRef.current = true;
          onCompleteRef.current();
        }
      }, EXIT_TRANSITION_MS);
    },
    [reducedMotion]
  );

  // Manage body scroll lock, focus accessibility, and StrictMode-safe timer cleanup
  useEffect(() => {
    completedRef.current = false;
    exitingRef.current = false;

    const previousOverflow = typeof document !== 'undefined' ? document.body.style.overflow : '';
    const previouslyFocused =
      typeof document !== 'undefined' && document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;

    if (typeof document !== 'undefined') {
      document.body.style.overflow = 'hidden';
    }
    skipButtonRef.current?.focus({ preventScroll: true });

    return () => {
      if (exitTimerRef.current !== null) {
        window.clearTimeout(exitTimerRef.current);
        exitTimerRef.current = null;
      }
      if (typeof document !== 'undefined') {
        document.body.style.overflow = previousOverflow;
      }
      if (previouslyFocused && previouslyFocused.isConnected) {
        previouslyFocused.focus({ preventScroll: true });
      }
    };
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        dismiss(true);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [dismiss]);

  useEffect(() => {
    const timers: number[] = [];
    let started = false;

    const scheduleSequence = () => {
      if (started) return;
      started = true;

      if (reducedMotion) {
        timers.push(window.setTimeout(() => dismiss(true), Math.min(durationMs, 1800)));
        return;
      }

      const stepInterval = Math.max(240, Math.floor((durationMs - 300) / WELCOME_SEQUENCE.length));

      WELCOME_SEQUENCE.forEach((_, idx) => {
        if (idx === 0) return;
        timers.push(
          window.setTimeout(() => {
            setActiveIndex(idx);
          }, idx * stepInterval)
        );
      });

      timers.push(
        window.setTimeout(() => {
          dismiss(false);
        }, durationMs)
      );
    };

    const isHidden =
      typeof document !== 'undefined' && document.visibilityState === 'hidden';

    const handleVisibilityChange = () => {
      if (document.visibilityState !== 'hidden') {
        scheduleSequence();
      }
    };

    if (isHidden) {
      document.addEventListener('visibilitychange', handleVisibilityChange);
    } else {
      scheduleSequence();
    }

    return () => {
      if (typeof document !== 'undefined') {
        document.removeEventListener('visibilitychange', handleVisibilityChange);
      }
      timers.forEach((t) => window.clearTimeout(t));
    };
  }, [dismiss, durationMs, reducedMotion]);

  const progressPct = reducedMotion
    ? 100
    : Math.min(100, Math.round(((activeIndex + 1) / WELCOME_SEQUENCE.length) * 100));

  const overlay = (
    <div
      className={`cif-welcome-backdrop ${exiting ? 'exiting' : ''}`}
      role="dialog"
      aria-modal="true"
      aria-label="Causal Intelligence Framework Welcome"
      aria-describedby="cif-welcome-subtitle"
      data-reduced-motion={reducedMotion ? 'true' : 'false'}
    >
      <button
        ref={skipButtonRef}
        type="button"
        className="cif-welcome-skip"
        onClick={() => dismiss(true)}
        aria-label="Skip welcome animation"
      >
        <span>Skip</span>
        <X size={13} aria-hidden="true" />
      </button>

      <div className="cif-welcome-stage">
        {/* Prominent central animated CIF causal network anchor (280×280) */}
        <div
          className="cif-welcome-logo-stage"
          data-cif-logo-stage="true"
          aria-hidden="true"
        >
          {!externalLogoManaged && (
            <CifAnimatedLogoSvg
              activeStepIndex={activeIndex}
              reducedMotion={reducedMotion}
            />
          )}
        </div>

        <div className="cif-welcome-identity">
          <h1 className="cif-welcome-title">KARANBODH</h1>
          <div className="cif-welcome-brand">CIF — Causal Intelligence Framework</div>
          <p className="cif-welcome-tagline">Decision Science Platform</p>
          <p id="cif-welcome-subtitle" className="cif-welcome-subtitle">
            Beyond prediction. Towards causality.
          </p>
        </div>

        <div className="cif-welcome-sequence" aria-label="Causal intelligence progression">
          {WELCOME_SEQUENCE.map((step, idx) => {
            const stateClass =
              idx === activeIndex ? 'active' : idx < activeIndex ? 'completed' : '';
            return (
              <span key={step} className="cif-welcome-step-wrap">
                <span className={`cif-welcome-step ${stateClass}`}>{step}</span>
                {idx < WELCOME_SEQUENCE.length - 1 && (
                  <ArrowRight size={11} className="cif-welcome-arrow" aria-hidden="true" />
                )}
              </span>
            );
          })}
        </div>

        <div
          className="cif-welcome-progress-track"
          role="progressbar"
          aria-label="Welcome sequence progress"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={progressPct}
        >
          <div className="cif-welcome-progress-fill" style={{ width: `${progressPct}%` }} />
        </div>

        {reducedMotion && (
          <div className="cif-welcome-status-line" aria-live="polite">
            Static intro active (reduced motion) — press Skip or Esc to continue
          </div>
        )}
      </div>
    </div>
  );

  if (typeof document !== 'undefined' && document.body) {
    return createPortal(overlay, document.body);
  }
  return overlay;
}

interface BoundaryProps {
  onFallback: (error: Error) => void;
  children: ReactNode;
}

interface BoundaryState {
  hasError: boolean;
}

class WelcomeErrorBoundary extends Component<BoundaryProps, BoundaryState> {
  state: BoundaryState = { hasError: false };

  static getDerivedStateFromError(): BoundaryState {
    return { hasError: true };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('[CIF WelcomeSplash] Failed to render welcome overlay:', error, info);
    this.props.onFallback(error);
  }

  render() {
    if (this.state.hasError) {
      return null;
    }
    return this.props.children;
  }
}

export function WelcomeSplash(props: WelcomeSplashProps) {
  const handleFallback = useCallback(
    (error: Error) => {
      if (props.onError) {
        props.onError(error);
      } else {
        props.onComplete();
      }
    },
    [props.onComplete, props.onError]
  );

  return (
    <WelcomeErrorBoundary onFallback={handleFallback}>
      <WelcomeSplashInner {...props} />
    </WelcomeErrorBoundary>
  );
}
