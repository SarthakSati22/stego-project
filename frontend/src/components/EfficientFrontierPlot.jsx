import { useState } from "react";

/**
 * Light-theme SVG chart plotting the Markowitz Efficient Frontier:
 * Minimum modeled variance (b^T Sigma b) across payload sizes B.
 */
export default function EfficientFrontierPlot({ frontier = [], compareRows = [], payloadBytes = 0, lambdaVal = 0.5 }) {
  const [focusMode, setFocusMode] = useState(true);

  if (!frontier || frontier.length < 2) {
    return null;
  }

  const width = 640;
  const height = 240;
  const pad = { top: 20, right: 24, bottom: 42, left: 68 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const fullMaxB = Math.max(...frontier.map((p) => p.payload_bytes), payloadBytes || 1, 1);
  const zoomMaxB = Math.min(fullMaxB, Math.max(payloadBytes * 2.2, 160));
  const maxB = focusMode && zoomMaxB < fullMaxB * 0.85 ? zoomMaxB : fullMaxB;

  const visibleFrontier = frontier.filter((p) => p.payload_bytes <= maxB * 1.05);
  const effectiveFrontier = visibleFrontier.length >= 2 ? visibleFrontier : frontier.slice(0, 2);

  const allVars = [
    ...effectiveFrontier.map((p) => p.unnormalized_variance),
    ...compareRows.filter((r) => r.modeled_risk_proxy != null).map((r) => r.modeled_risk_proxy),
  ];
  const maxV = Math.max(...allVars, 1) * 1.12;

  const sx = (b) => pad.left + (Math.min(b, maxB) / maxB) * plotW;
  const sy = (v) => pad.top + plotH - (Math.min(v, maxV) / maxV) * plotH;

  const pathD = effectiveFrontier
    .map((pt, i) => `${i === 0 ? "M" : "L"} ${sx(pt.payload_bytes).toFixed(1)} ${sy(pt.unnormalized_variance).toFixed(1)}`)
    .join(" ");

  const yTicks = [0, 0.25, 0.5, 0.75, 1.0].map((t) => ({
    val: Math.round(maxV * t),
    y: sy(maxV * t),
  }));

  const xTicks = [0, 0.25, 0.5, 0.75, 1.0].map((t) => ({
    val: Math.round(maxB * t),
    x: sx(maxB * t),
  }));

  const highlightMarkers = compareRows
    .filter((r) => r.status === "success" && r.modeled_risk_proxy != null)
    .filter((r) =>
      ["fixed", "adaptive", "max_complexity_greedy", "capacity_proportional", "portfolio"].includes(r.strategy_key)
    )
    .filter(
      (r) =>
        r.strategy_key !== "portfolio" ||
        Math.abs((r.lambda_param ?? 0.5) - lambdaVal) < 0.011 ||
        r.lambda_param === 0
    );

  const markerColor = (r) => {
    if (r.strategy_key === "portfolio") return "#315e9e";
    if (r.strategy_key === "max_complexity_greedy") return "#b7791f";
    if (r.strategy_key === "fixed") return "#697386";
    return "#26845b";
  };

  const formatVar = (v) => (v >= 10000 ? `${(v / 1000).toFixed(0)}k` : v >= 1000 ? `${(v / 1000).toFixed(1)}k` : v);

  return (
    <div style={{ width: "100%" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8, flexWrap: "wrap", gap: 8 }}>
        <span style={{ fontSize: 13, fontWeight: 500, color: "var(--text-primary)" }}>
          Efficient Frontier (Modeled Variance Proxy vs. Payload Size)
        </span>
        <div style={{ display: "flex", gap: 6 }}>
          <button
            type="button"
            className="btn-secondary"
            style={{
              padding: "4px 10px",
              fontSize: 12,
              borderColor: focusMode ? "var(--blue)" : "var(--border-strong)",
              color: focusMode ? "var(--blue)" : "var(--text-secondary)",
            }}
            onClick={() => setFocusMode(true)}
          >
            Focus near {payloadBytes} B
          </button>
          <button
            type="button"
            className="btn-secondary"
            style={{
              padding: "4px 10px",
              fontSize: 12,
              borderColor: !focusMode ? "var(--blue)" : "var(--border-strong)",
              color: !focusMode ? "var(--blue)" : "var(--text-secondary)",
            }}
            onClick={() => setFocusMode(false)}
          >
            Full range ({fullMaxB} B)
          </button>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{
          width: "100%",
          height: "auto",
          display: "block",
          background: "#ffffff",
          border: "1px solid var(--border)",
          borderRadius: "6px",
        }}
      >
        {yTicks.map((t, i) => (
          <g key={i}>
            <line
              x1={pad.left}
              y1={t.y}
              x2={width - pad.right}
              y2={t.y}
              stroke="#e5e7eb"
              strokeWidth="1"
              strokeDasharray={i === 0 ? undefined : "3 3"}
            />
            <text
              x={pad.left - 8}
              y={t.y + 3}
              textAnchor="end"
              fill="#697386"
              fontSize="11"
              fontFamily="ui-monospace, monospace"
            >
              {formatVar(t.val)}
            </text>
          </g>
        ))}

        {xTicks.map((t, i) => (
          <g key={i}>
            <line x1={t.x} y1={pad.top + plotH} x2={t.x} y2={pad.top + plotH + 4} stroke="#d1d5db" strokeWidth="1" />
            <text
              x={t.x}
              y={pad.top + plotH + 17}
              textAnchor="middle"
              fill="#697386"
              fontSize="11"
              fontFamily="ui-monospace, monospace"
            >
              {t.val} B
            </text>
          </g>
        ))}

        <text x={pad.left + plotW / 2} y={height - 6} textAnchor="middle" fill="#697386" fontSize="11">
          Payload Size B (bytes)
        </text>
        <text
          x={16}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          fill="#697386"
          fontSize="11"
          transform={`rotate(-90 16 ${pad.top + plotH / 2})`}
        >
          Modeled Variance (bᵀΣb)
        </text>

        {payloadBytes > 0 && (
          <line
            x1={sx(payloadBytes)}
            y1={pad.top}
            x2={sx(payloadBytes)}
            y2={pad.top + plotH}
            stroke="#315e9e"
            strokeOpacity="0.4"
            strokeWidth="1"
            strokeDasharray="4 3"
          />
        )}

        <path d={pathD} fill="none" stroke="#315e9e" strokeWidth="2" />

        {effectiveFrontier.map((pt, i) => (
          <circle key={i} cx={sx(pt.payload_bytes)} cy={sy(pt.unnormalized_variance)} r="2.5" fill="#315e9e" />
        ))}

        {highlightMarkers.map((r, idx) => (
          <circle
            key={idx}
            cx={sx(payloadBytes)}
            cy={sy(r.modeled_risk_proxy)}
            r={r.strategy_key === "portfolio" ? "5" : "4"}
            fill={markerColor(r)}
            stroke="#ffffff"
            strokeWidth="1.5"
          >
            <title>{`${r.strategy_name}: ${r.modeled_risk_proxy} (b^T Sigma b)`}</title>
          </circle>
        ))}
      </svg>

      <div className="alloc-legend" style={{ marginTop: 8, fontSize: 12 }}>
        <span className="legend-entry">
          <span className="legend-swatch" style={{ background: "#315e9e" }} />
          <span>Markowitz Frontier &amp; QP Operating Points</span>
        </span>
        <span className="legend-entry">
          <span className="legend-swatch" style={{ background: "#26845b" }} />
          <span>Adaptive / Cap-Proportional</span>
        </span>
        <span className="legend-entry">
          <span className="legend-swatch" style={{ background: "#697386" }} />
          <span>Fixed Split</span>
        </span>
        <span className="legend-entry">
          <span className="legend-swatch" style={{ background: "#b7791f" }} />
          <span>Greedy</span>
        </span>
      </div>
    </div>
  );
}
