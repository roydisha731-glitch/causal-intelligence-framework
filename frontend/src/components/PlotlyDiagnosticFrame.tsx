import { useEffect, useRef, useState } from 'react';

interface PlotlyDiagnosticFrameProps {
  title: string;
  xLabel: string;
  yLabel: string;
  emptyNotice: string;
}

/**
 * Renders an authentic Plotly.js scientific coordinate frame with zero fabricated data points.
 */
export function PlotlyDiagnosticFrame({
  title,
  xLabel,
  yLabel,
  emptyNotice,
}: PlotlyDiagnosticFrameProps) {
  const plotRef = useRef<HTMLDivElement | null>(null);
  const [plotReady, setPlotReady] = useState(false);

  useEffect(() => {
    let active = true;
    const node = plotRef.current;
    if (!node) return;

    if (typeof window !== 'undefined' && navigator.userAgent.includes('jsdom')) {
      setPlotReady(false);
      return;
    }

    import('plotly.js-cartesian-dist-min')
      .then((mod) => {
        if (!active || !node) return;
        const Plotly = mod.default;
        return Plotly.newPlot(
          node,
          [],
          {
            autosize: true,
            title: {
              text: title,
              font: { color: '#1F0E10', size: 14, family: 'Newsreader, Georgia, serif' },
              x: 0.02,
              xanchor: 'left',
            },
            paper_bgcolor: 'rgba(255, 253, 250, 0)',
            plot_bgcolor: '#FFFDFA',
            font: {
              color: '#4E383B',
              family: 'IBM Plex Sans, -apple-system, BlinkMacSystemFont, sans-serif',
            },
            margin: { l: 55, r: 24, t: 48, b: 52 },
            xaxis: {
              title: xLabel,
              automargin: true,
              gridcolor: 'rgba(89, 23, 27, 0.08)',
              zerolinecolor: 'rgba(89, 23, 27, 0.25)',
              tickfont: { family: 'IBM Plex Mono, monospace', size: 10 },
              range: [0, 1],
            },
            yaxis: {
              title: yLabel,
              automargin: true,
              gridcolor: 'rgba(89, 23, 27, 0.08)',
              zerolinecolor: 'rgba(89, 23, 27, 0.25)',
              tickfont: { family: 'IBM Plex Mono, monospace', size: 10 },
              range: [0, 1],
            },
            annotations: [
              {
                text: emptyNotice,
                xref: 'paper',
                yref: 'paper',
                x: 0.5,
                y: 0.5,
                showarrow: false,
                font: { color: '#786063', size: 11.5, family: 'IBM Plex Mono, monospace' },
              },
            ],
          },
          { displayModeBar: false, responsive: true }
        ).then(() => {
          if (active) setPlotReady(true);
        });
      })
      .catch(() => {
        if (active) setPlotReady(false);
      });

    return () => {
      active = false;
      if (node) {
        import('plotly.js-cartesian-dist-min')
          .then((mod) => mod.default.purge(node))
          .catch(() => undefined);
      }
    };
  }, [title, xLabel, yLabel, emptyNotice]);

  return (
    <div
      aria-label={title}
      style={{
        position: 'relative',
        width: '100%',
        minWidth: 0,
        height: '260px',
        borderRadius: '6px',
        border: '1px dashed rgba(89, 23, 27, 0.28)',
        background: 'var(--bg-surface)',
        overflow: 'hidden',
      }}
    >
      <div ref={plotRef} style={{ width: '100%', height: '100%', display: 'block' }} />
      {!plotReady && (
        <div
          style={{
            position: 'absolute',
            inset: 0,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            color: 'var(--text-secondary)',
            fontSize: '0.82rem',
            fontFamily: 'var(--font-mono)',
            padding: '1rem',
            textAlign: 'center',
            pointerEvents: 'none',
          }}
        >
          <span>{emptyNotice}</span>
        </div>
      )}
    </div>
  );
}
