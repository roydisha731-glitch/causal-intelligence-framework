import { useEffect, useRef, useState } from 'react';

interface PlotlyChartProps {
  title: string;
  data: Record<string, unknown>[];
  layout?: Record<string, unknown>;
  height?: number;
  fallbackText?: string;
}

/**
 * Reusable lazy-loaded Plotly.js chart container styled in the warm cream & burgundy CIF theme.
 *
 * Keeps Plotly's mount div strictly empty of React children so no fallback or explanatory
 * text can ever render behind, beside, or underneath the rendered SVG canvas.
 */
export function PlotlyChart({
  title,
  data,
  layout,
  height = 320,
  fallbackText,
}: PlotlyChartProps) {
  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const plotRef = useRef<HTMLDivElement | null>(null);
  const [plotReady, setPlotReady] = useState(false);

  useEffect(() => {
    let active = true;
    const node = plotRef.current;
    const wrapper = wrapperRef.current;
    if (!node) return;

    if (typeof window !== 'undefined' && navigator.userAgent.includes('jsdom')) {
      setPlotReady(false);
      return;
    }

    let resizeObserver: ResizeObserver | null = null;
    let plotlyRef: typeof import('plotly.js-cartesian-dist-min').default | null = null;

    const customXAxis = (layout?.xaxis as Record<string, unknown> | undefined) ?? {};
    const customYAxis = (layout?.yaxis as Record<string, unknown> | undefined) ?? {};
    const customMargin = (layout?.margin as Record<string, unknown> | undefined) ?? {};
    const customLegend = (layout?.legend as Record<string, unknown> | undefined) ?? {};

    const mergedLayout: Record<string, unknown> = {
      autosize: true,
      title: {
        text: title,
        font: {
          color: '#1F0E10',
          size: 13,
          family: 'Newsreader, Georgia, serif',
        },
        x: 0.01,
        xanchor: 'left',
        y: 0.98,
        yanchor: 'top',
      },
      paper_bgcolor: 'rgba(255, 253, 250, 0)',
      plot_bgcolor: '#FFFDFA',
      font: {
        color: '#4E383B',
        family: 'IBM Plex Sans, -apple-system, BlinkMacSystemFont, sans-serif',
        size: 11,
      },
      colorway: ['#59171B', '#1A6852', '#9A5A12', '#4C3B78', '#0F6B6B', '#A61C3C'],
      ...layout,
      margin: { l: 64, r: 28, t: 74, b: 64, ...customMargin },
      legend: {
        orientation: 'h',
        yanchor: 'bottom',
        y: 1.02,
        xanchor: 'left',
        x: 0,
        bgcolor: 'rgba(255, 253, 250, 0.85)',
        font: { size: 11 },
        ...customLegend,
      },
      xaxis: {
        automargin: true,
        gridcolor: 'rgba(89, 23, 27, 0.08)',
        zerolinecolor: 'rgba(89, 23, 27, 0.28)',
        linecolor: 'rgba(89, 23, 27, 0.22)',
        tickfont: { family: 'IBM Plex Mono, monospace', size: 10 },
        ...customXAxis,
      },
      yaxis: {
        automargin: true,
        gridcolor: 'rgba(89, 23, 27, 0.08)',
        zerolinecolor: 'rgba(89, 23, 27, 0.28)',
        linecolor: 'rgba(89, 23, 27, 0.22)',
        tickfont: { family: 'IBM Plex Mono, monospace', size: 10 },
        ...customYAxis,
      },
    };

    import('plotly.js-cartesian-dist-min')
      .then((mod) => {
        if (!active || !node) return;
        const Plotly = mod.default;
        plotlyRef = Plotly;
        return Plotly.newPlot(node, data, mergedLayout, {
          displayModeBar: false,
          responsive: true,
        }).then(() => {
          if (!active) return;
          setPlotReady(true);
          if (wrapper && typeof ResizeObserver !== 'undefined') {
            resizeObserver = new ResizeObserver(() => {
              if (active && node && plotlyRef?.Plots?.resize) {
                try {
                  plotlyRef.Plots.resize(node);
                } catch {
                  // Ignore resize during teardown
                }
              }
            });
            resizeObserver.observe(wrapper);
          }
        });
      })
      .catch(() => {
        if (active) setPlotReady(false);
      });

    return () => {
      active = false;
      if (resizeObserver) {
        resizeObserver.disconnect();
      }
      if (node) {
        if (plotlyRef) {
          try {
            plotlyRef.purge(node);
          } catch {
            // Ignore cleanup errors
          }
        } else {
          import('plotly.js-cartesian-dist-min')
            .then((mod) => mod.default.purge(node))
            .catch(() => undefined);
        }
      }
    };
  }, [title, data, layout]);

  return (
    <div
      ref={wrapperRef}
      className="cif-plotly-wrapper"
      aria-label={title}
      style={{
        position: 'relative',
        width: '100%',
        minWidth: 0,
        height: `${height}px`,
        borderRadius: '6px',
        border: '1px solid var(--border-subtle)',
        background: 'var(--bg-surface)',
        overflow: 'hidden',
        boxSizing: 'border-box',
      }}
    >
      <div
        ref={plotRef}
        className="cif-plotly-mount"
        style={{
          width: '100%',
          height: '100%',
          display: 'block',
          overflow: 'hidden',
        }}
      />
      {!plotReady && (
        <div
          style={{
            position: 'absolute',
            inset: 0,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '1rem',
            textAlign: 'center',
            color: 'var(--text-muted)',
            fontSize: '0.8rem',
            fontFamily: 'var(--font-mono)',
            pointerEvents: 'none',
          }}
        >
          <span>{fallbackText || `${title} (Plotly visualization)`}</span>
        </div>
      )}
    </div>
  );
}
