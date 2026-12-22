import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';

export const CIF_LOGO_SPLASH_SIZE = 280;
export const CIF_LOGO_HEADER_SIZE = 38;

/**
 * Single session-wide timeline epoch shared across the splash logo,
 * persistent header logo, and responsive dashboard hero logo so every
 * instance stays phase-synchronized without duplicate animation loops.
 */
const SHARED_TIMELINE_EPOCH_MS =
  typeof performance !== 'undefined' ? performance.now() : Date.now();

export function getSharedLogoTimelineOffsetSec(): number {
  const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
  return Math.max(0, (now - SHARED_TIMELINE_EPOCH_MS) / 1000);
}

export interface CifAnimatedLogoSvgProps {
  /** Number of active steps (0-4) during splash choreography, or 'all' when docked/hero */
  activeStepIndex?: number | 'all';
  reducedMotion?: boolean;
  docked?: boolean;
  /** Phase-lock animations to the shared session epoch (default true) */
  syncToSharedTimeline?: boolean;
}

const CAUSAL_LINKS: Array<[number, number, number, number]> = [
  [78, 92, 120, 74],
  [162, 92, 120, 74],
  [78, 92, 120, 120],
  [162, 92, 120, 120],
  [74, 142, 120, 120],
  [166, 142, 120, 120],
  [120, 74, 120, 120],
  [120, 120, 120, 168],
  [74, 142, 120, 168],
  [166, 142, 120, 168],
  [78, 92, 74, 142],
  [162, 92, 166, 142],
];

const PERIPHERAL_NODES = [
  { cx: 120, cy: 74, r: 6.5 },
  { cx: 78, cy: 92, r: 6 },
  { cx: 162, cy: 92, r: 6 },
  { cx: 74, cy: 142, r: 6 },
  { cx: 166, cy: 142, r: 6 },
  { cx: 120, cy: 168, r: 6.5 },
];

const GLOW_PARTICLES = [
  { cx: 52, cy: 62, r: 2.2 },
  { cx: 186, cy: 56, r: 2.6 },
  { cx: 46, cy: 174, r: 2.0 },
  { cx: 192, cy: 178, r: 2.4 },
  { cx: 120, cy: 22, r: 1.8 },
];

/**
 * Original CIF animated causal network logo (unchanged design & animation style).
 * Preserves Burgundy (#59171B) & Blush (#FED7B8) identity, orbital rings,
 * pulsing core, flowing pathways, glowing particles, and peripheral node activity.
 */
export function CifAnimatedLogoSvg({
  activeStepIndex = 'all',
  reducedMotion = false,
  docked = false,
  syncToSharedTimeline = true,
}: CifAnimatedLogoSvgProps) {
  const uid = useId().replace(/:/g, '');
  const glowId = `cifBrainGlow-${uid}`;
  const strokeId = `cifStrokeGrad-${uid}`;

  // Capture shared session offset once on mount so resizing never resets progress
  const mountOffsetSec = useMemo(
    () => (syncToSharedTimeline ? getSharedLogoTimelineOffsetSec() : 0),
    [syncToSharedTimeline]
  );

  const syncedDelayStyle = (staggerSec = 0) => {
    if (reducedMotion) return undefined;
    const delaySec = staggerSec - mountOffsetSec;
    return { animationDelay: `${delaySec.toFixed(3)}s` };
  };

  return (
    <svg
      viewBox="0 0 240 240"
      width="100%"
      height="100%"
      role="presentation"
      className={`cif-logo-svg ${docked ? 'is-docked' : ''}`}
      data-cif-animated-logo="true"
      data-shared-timeline={syncToSharedTimeline ? 'true' : 'false'}
    >
      <defs>
        <radialGradient id={glowId} cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#FED7B8" stopOpacity={docked ? '0.68' : '0.92'} />
          <stop offset="45%" stopColor="#B8534E" stopOpacity={docked ? '0.38' : '0.52'} />
          <stop offset="100%" stopColor="#59171B" stopOpacity="0" />
        </radialGradient>
        <linearGradient id={strokeId} x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#FED7B8" />
          <stop offset="55%" stopColor="#E39A7D" />
          <stop offset="100%" stopColor="#9C393D" />
        </linearGradient>
      </defs>

      {/* Ambient glow */}
      <circle
        cx="120"
        cy="120"
        r="92"
        fill={`url(#${glowId})`}
        className={reducedMotion ? undefined : 'cif-welcome-core-pulse'}
        style={syncedDelayStyle(0)}
      />

      {/* Outer clockwise orbital ring */}
      <g
        className={reducedMotion ? undefined : 'cif-welcome-orbit-cw'}
        style={syncedDelayStyle(0)}
      >
        <circle
          cx="120"
          cy="120"
          r="98"
          fill="none"
          stroke="#FED7B8"
          strokeOpacity={docked ? '0.36' : '0.24'}
          strokeWidth={docked ? '1.8' : '1.05'}
          strokeDasharray="6 6"
        />
        <circle cx="218" cy="120" r={docked ? '4.5' : '3.2'} fill="#FED7B8" fillOpacity="0.9" />
        <circle cx="22" cy="120" r={docked ? '3.4' : '2.2'} fill="#FED7B8" fillOpacity="0.65" />
      </g>

      {/* Inner counter-clockwise orbital ring */}
      <g
        className={reducedMotion ? undefined : 'cif-welcome-orbit-ccw'}
        style={syncedDelayStyle(0)}
      >
        <circle
          cx="120"
          cy="120"
          r="76"
          fill="none"
          stroke="#FED7B8"
          strokeOpacity={docked ? '0.45' : '0.34'}
          strokeWidth={docked ? '2' : '1.25'}
          strokeDasharray="16 10"
        />
        <circle cx="120" cy="44" r={docked ? '4.2' : '3'} fill="#FED7B8" />
        <circle cx="120" cy="196" r={docked ? '3.6' : '2.5'} fill="#E39A7D" />
      </g>

      {/* Soft glowing particles */}
      {GLOW_PARTICLES.map((p, idx) => (
        <circle
          key={idx}
          cx={p.cx}
          cy={p.cy}
          r={docked ? p.r * 1.25 : p.r}
          fill="#FED7B8"
          className={reducedMotion ? undefined : 'cif-welcome-particle'}
          style={syncedDelayStyle(idx * 0.3)}
        />
      ))}

      {/* Central Causal Brain / Network Graph */}
      <g>
        {CAUSAL_LINKS.map(([x1, y1, x2, y2], idx) => (
          <line
            key={idx}
            x1={x1}
            y1={y1}
            x2={x2}
            y2={y2}
            stroke={`url(#${strokeId})`}
            strokeWidth={docked ? '2.8' : '1.75'}
            strokeOpacity="0.86"
            className={reducedMotion ? undefined : 'cif-welcome-link-flow'}
            style={syncedDelayStyle(0)}
          />
        ))}

        {PERIPHERAL_NODES.map((node, idx) => {
          const isLit = activeStepIndex === 'all' || idx <= activeStepIndex + 1;
          return (
            <g
              key={idx}
              className={reducedMotion ? undefined : 'cif-logo-node-activity'}
              style={syncedDelayStyle(idx * 0.35)}
            >
              <circle
                cx={node.cx}
                cy={node.cy}
                r={node.r + 3.5}
                fill="#FED7B8"
                fillOpacity={isLit ? 0.28 : 0.08}
              />
              <circle
                cx={node.cx}
                cy={node.cy}
                r={docked ? node.r + 1.1 : node.r}
                fill={isLit ? '#FED7B8' : '#7E2B30'}
                stroke="#FED7B8"
                strokeWidth="1.4"
              />
            </g>
          );
        })}

        {/* Glowing central core */}
        <circle cx="120" cy="120" r="21" fill="#59171B" stroke="#FED7B8" strokeWidth="2.3" />
        <circle cx="120" cy="120" r="11" fill="#FED7B8" />
        <circle cx="120" cy="120" r="5" fill="#59171B" />
      </g>
    </svg>
  );
}

interface LogoRect {
  x: number;
  y: number;
  size: number;
}

export interface PersistentCifLogoProps {
  /** 'splash' when prominently displayed on welcome screen; 'docked' in dashboard header */
  mode: 'splash' | 'docked';
  activeStepIndex: number | 'all';
  reducedMotion?: boolean;
}

function measureTargetRect(selector: string, fallback: LogoRect): LogoRect {
  if (typeof document === 'undefined') return fallback;
  const el = document.querySelector(selector);
  if (!el) return fallback;
  const r = el.getBoundingClientRect();
  if (r.width <= 0 || r.height <= 0) return fallback;
  const size = Math.min(r.width, r.height);
  return {
    x: r.left + (r.width - size) / 2,
    y: r.top + (r.height - size) / 2,
    size,
  };
}

function getDefaultSplashRect(): LogoRect {
  if (typeof window === 'undefined') {
    return { x: 0, y: 0, size: CIF_LOGO_SPLASH_SIZE };
  }
  return {
    x: Math.max(16, (window.innerWidth - CIF_LOGO_SPLASH_SIZE) / 2),
    y: Math.max(48, window.innerHeight * 0.2),
    size: CIF_LOGO_SPLASH_SIZE,
  };
}

const DEFAULT_HEADER_RECT: LogoRect = {
  x: 286,
  y: 5,
  size: CIF_LOGO_HEADER_SIZE,
};

/**
 * Single persistent CIF logo instance mounted once for the entire app session.
 * Smoothly transitions via GPU-accelerated FLIP transform between the welcome
 * splash stage and the dashboard header dock without ever unmounting, stopping,
 * or resetting its continuous orbital and causal network animations.
 */
export function PersistentCifLogo({
  mode,
  activeStepIndex,
  reducedMotion = false,
}: PersistentCifLogoProps) {
  const [rect, setRect] = useState<LogoRect>(() =>
    mode === 'splash'
      ? measureTargetRect('[data-cif-logo-stage]', getDefaultSplashRect())
      : measureTargetRect('[data-cif-logo-dock]', DEFAULT_HEADER_RECT)
  );
  const [isFlying, setIsFlying] = useState(false);
  const prevModeRef = useRef<'splash' | 'docked'>(mode);
  const flightTimerRef = useRef<number | null>(null);

  const syncToTarget = (targetMode: 'splash' | 'docked') => {
    const next =
      targetMode === 'splash'
        ? measureTargetRect('[data-cif-logo-stage]', getDefaultSplashRect())
        : measureTargetRect('[data-cif-logo-dock]', DEFAULT_HEADER_RECT);
    setRect((prev) =>
      Math.abs(prev.x - next.x) < 0.5 &&
      Math.abs(prev.y - next.y) < 0.5 &&
      Math.abs(prev.size - next.size) < 0.5
        ? prev
        : next
    );
  };

  useLayoutEffect(() => {
    const modeChanged = prevModeRef.current !== mode;
    prevModeRef.current = mode;

    if (modeChanged && !reducedMotion) {
      setIsFlying(true);
      if (flightTimerRef.current !== null) {
        window.clearTimeout(flightTimerRef.current);
      }
      flightTimerRef.current = window.setTimeout(() => {
        flightTimerRef.current = null;
        setIsFlying(false);
      }, 680);
    }

    // Measure immediately and again on next animation frame in case the splash stage just mounted
    syncToTarget(mode);
    const rafId = window.requestAnimationFrame(() => syncToTarget(mode));

    return () => {
      window.cancelAnimationFrame(rafId);
    };
  }, [mode, reducedMotion]);

  useEffect(() => {
    return () => {
      if (flightTimerRef.current !== null) {
        window.clearTimeout(flightTimerRef.current);
      }
    };
  }, []);

  // Track layout shifts (window resize, sidebar collapse/expand) while keeping single instance alive
  useEffect(() => {
    if (typeof window === 'undefined') return;

    const handleSync = () => syncToTarget(mode);
    window.addEventListener('resize', handleSync);

    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(() => {
        syncToTarget(mode);
      });
      const dockEl = document.querySelector('[data-cif-logo-dock]');
      const topbarEl = document.querySelector('.cif-topbar');
      const stageEl = document.querySelector('[data-cif-logo-stage]');
      if (dockEl) observer.observe(dockEl);
      if (topbarEl) observer.observe(topbarEl);
      if (stageEl) observer.observe(stageEl);
    }

    // Smoothly track sidebar width CSS transition when collapsing/expanding
    const shellEl = document.querySelector('.cif-shell');
    let rafTrackId: number | null = null;
    const onShellTransitionRun = () => {
      const start = performance.now();
      const tick = (now: number) => {
        syncToTarget(mode);
        if (now - start < 320) {
          rafTrackId = window.requestAnimationFrame(tick);
        }
      };
      if (rafTrackId !== null) window.cancelAnimationFrame(rafTrackId);
      rafTrackId = window.requestAnimationFrame(tick);
    };
    shellEl?.addEventListener('transitionstart', onShellTransitionRun);
    shellEl?.addEventListener('transitionend', handleSync);

    return () => {
      window.removeEventListener('resize', handleSync);
      observer?.disconnect();
      shellEl?.removeEventListener('transitionstart', onShellTransitionRun);
      shellEl?.removeEventListener('transitionend', handleSync);
      if (rafTrackId !== null) window.cancelAnimationFrame(rafTrackId);
    };
  }, [mode]);

  const scale = rect.size / CIF_LOGO_SPLASH_SIZE;
  const isDocked = mode === 'docked';

  const layer = (
    <div
      className={`cif-persistent-logo-layer ${isDocked ? 'is-docked' : 'is-splash'} ${
        isFlying ? 'is-flying' : ''
      }`}
      data-testid="persistent-cif-logo"
      data-logo-mode={mode}
      data-reduced-motion={reducedMotion ? 'true' : 'false'}
      aria-hidden="true"
      style={{
        width: `${CIF_LOGO_SPLASH_SIZE}px`,
        height: `${CIF_LOGO_SPLASH_SIZE}px`,
        transform: `translate3d(${rect.x}px, ${rect.y}px, 0) scale(${scale})`,
      }}
    >
      <CifAnimatedLogoSvg
        activeStepIndex={isDocked ? 'all' : activeStepIndex}
        reducedMotion={reducedMotion}
        docked={isDocked && !isFlying}
      />
    </div>
  );

  if (typeof document !== 'undefined' && document.body) {
    return createPortal(layer, document.body);
  }
  return layer;
}
