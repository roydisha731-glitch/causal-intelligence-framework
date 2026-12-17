import { useEffect, useRef } from 'react';

interface PlotlyDiagnosticFrameProps {
  title: string;
  xLabel: string;
  yLabel: string;
  emptyNotice: string;
}

/**
 * Renders an authentic Plotly.js scientific coordinate frame with zero fabricated data points.
 * In Phases 2-5, empirical overlap, calibration, and sensitivity series bind directly here.
 */
export function PlotlyDiagnosticFrame({
  title,
  xLabel,
  yLabel,
  emptyNotice,
}: PlotlyDiagnosticFrameProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    const node = containerRef.current;
    if (!node) return;

    // Avoid WebGL/canvas DOM errors inside lightweight jsdom test runs
    if (typeof window !== 'undefined' && navigator.userAgent.includes('jsdom')) {
      return;
    }

    import('plotly.js-dist-min')
      .then((mod) => {
        if (!active || !node) return;
        const Plotly = mod.default;
        Plotly.newPlot(
          node,
          [],
          {
            title: { text: title, font: { color: '#eaf2ff', size: 14 } },
            paper_bgcolor: 'rgba(6, 13, 28, 0)',
            plot_bgcolor: 'rgba(11, 21, 42, 0.75)',
            font: { color: '#9fb4d4', family: 'Inter, sans-serif' },
            margin: { l: 55, r: 24, t: 44, b: 48 },
            xaxis: {
              title: xLabel,
              gridcolor: 'rgba(96, 165, 250, 0.14)',
              zerolinecolor: 'rgba(96, 165, 250, 0.25)',
              range: [0, 1],
            },
            yaxis: {
              title: yLabel,
              gridcolor: 'rgba(96, 165, 250, 0.14)',
              zerolinecolor: 'rgba(96, 165, 250, 0.25)',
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
                font: { color: '#9fb4d4', size: 12 },
              },
            ],
          },
          { displayModeBar: false, responsive: true }
        );
      })
      .catch(() => {
        // Fallback notice already rendered cleanly in DOM below if Plotly fails to load
      });

    return () => {
      active = false;
      if (node) {
        import('plotly.js-dist-min')
          .then((mod) => mod.default.purge(node))
          .catch(() => undefined);
      }
    };
  }, [title, xLabel, yLabel, emptyNotice]);

  return (
    <div style={{ width: '100%' }}>
      <div
        ref={containerRef}
        aria-label={title}
        style={{
          width: '100%',
          height: '260px',
          borderRadius: '10px',
          border: '1px dashed rgba(96, 165, 250, 0.28)',
          background: 'rgba(6, 13, 28, 0.55)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          color: '#9fb4d4',
          fontSize: '0.85rem',
          padding: '1rem',
          textAlign: 'center',
        }}
      >
        <span>{emptyNotice}</span>
      </div>
    </div>
  );
}
