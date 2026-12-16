import { useEffect, useState } from "react";
import EfficientFrontierPlot from "./components/EfficientFrontierPlot.jsx";
import {
  IconAlert,
  IconAudio,
  IconCheck,
  IconChevron,
  IconDownload,
  IconImage,
  IconVideo,
  IconX,
} from "./components/Icons.jsx";

const API = import.meta.env.VITE_API || (import.meta.env.PROD ? "" : "http://127.0.0.1:8000");

async function call(path, body) {
  const r = await fetch(
    API + path,
    body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined
  );
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail ?? data));
  }
  return data;
}

const fmt = (x, d = 1) => (x == null ? "--" : Number(x).toFixed(d));

const PRIMARY_STRATEGIES = [
  {
    key: "fixed",
    name: "Fixed",
    desc: "Divides payload equally across carriers with capacity overflow redistribution.",
  },
  {
    key: "adaptive",
    name: "Adaptive",
    desc: "Weights each carrier by measured signal complexity and usable capacity.",
  },
  {
    key: "portfolio",
    name: "Risk-Portfolio (Markowitz)",
    desc: "Convex QP solver balancing modeled risk variance against capacity share.",
  },
];

export default function ThreeCarrier() {
  const [clips, setClips] = useState([]);
  const [opts, setOpts] = useState(null);
  const [allStrategies, setAllStrategies] = useState([]);

  const [clip, setClip] = useState("");
  const [videoMode, setVideoMode] = useState("standard");

  // Two genuine backend partitioning modes:
  // "portfolio" -> all 8 Markowitz / heuristic / baseline strategies
  // "erasure"   -> original stego-project k-of-n erasure / replication / detector risk plans
  const [allocMode, setAllocMode] = useState("portfolio");
  const [selectedStrategy, setSelectedStrategy] = useState("portfolio");
  const [lambdaRisk, setLambdaRisk] = useState(0.5);
  const [erasurePlan, setErasurePlan] = useState("erasure_2of3");

  const [secret, setSecret] = useState("Confidential project test message 2026");
  const [pass, setPass] = useState("workbench-passphrase");
  const [scenario, setScenario] = useState("clean");

  const [analysis, setAnalysis] = useState(null);
  const [livePreview, setLivePreview] = useState(null);
  const [compareData, setCompareData] = useState(null);
  const [job, setJob] = useState(null);
  const [extractRes, setExtractRes] = useState(null);
  const [sweepTable, setSweepTable] = useState(null);

  const [showCarrierTech, setShowCarrierTech] = useState(false);
  const [showAdvancedCompare, setShowAdvancedCompare] = useState(false);
  const [showResultTech, setShowResultTech] = useState(false);

  const [busy, setBusy] = useState("");
  const [err, setErr] = useState("");

  useEffect(() => {
    Promise.all([call("/clips?split=test&limit=20"), call("/options3"), call("/portfolio/strategies")])
      .then(([c, o, s]) => {
        setClips(c);
        setOpts(o);
        setAllStrategies(s.strategies || []);
        if (c.length) setClip(c[0].clip_id);
      })
      .catch((e) => {
        setErr(`Unable to reach backend API (${e.message}).`);
      });
  }, []);

  useEffect(() => {
    if (!clip) return;
    let cancelled = false;
    call("/portfolio/analyze", { clip_id: clip, video_mode: videoMode })
      .then((res) => {
        if (!cancelled) {
          setAnalysis(res);
          setCompareData(null);
        }
      })
      .catch((e) => {
        if (!cancelled) setErr(e.message);
      });
    return () => {
      cancelled = true;
    };
  }, [clip, videoMode]);

  useEffect(() => {
    if (!clip || !secret || allocMode !== "portfolio") return;
    let active = true;
    const timer = setTimeout(() => {
      call("/portfolio/compare", {
        clip_id: clip,
        secret,
        lambda_risk: lambdaRisk,
        video_mode: videoMode,
      })
        .then((res) => {
          if (active) setLivePreview(res);
        })
        .catch(() => {});
    }, 180);
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [clip, secret, lambdaRisk, videoMode, selectedStrategy, allocMode]);

  const run = async (label, fn) => {
    setErr("");
    setBusy(label);
    try {
      await fn();
    } catch (e) {
      setErr(e.message);
    } finally {
      setBusy("");
    }
  };

  const runComparison = () =>
    run("Comparing all 8 allocation strategies...", async () => {
      const data = await call("/portfolio/compare", {
        clip_id: clip,
        secret: secret || "Benchmark payload",
        lambda_risk: lambdaRisk,
        video_mode: videoMode,
      });
      setCompareData(data);
      setLivePreview(data);
    });

  const handleEmbed = () =>
    run("Encrypting and embedding payload...", async () => {
      setJob(null);
      setExtractRes(null);
      setSweepTable(null);

      let payload;
      if (allocMode === "portfolio") {
        const planName = videoMode === "motion" ? "markowitz_split3_motion" : "markowitz_split3";
        payload = {
          clip_id: clip,
          secret,
          passphrase: pass,
          plan: planName,
          alloc_strategy: selectedStrategy,
          lambda_risk: lambdaRisk,
        };
      } else {
        payload = {
          clip_id: clip,
          secret,
          passphrase: pass,
          plan: erasurePlan,
        };
      }
      setJob(await call("/embed3", payload));
    });

  const handleExtract = () =>
    run("Extracting and authenticating payload...", async () => {
      setSweepTable(null);
      const res = await call("/extract3", {
        job_id: job.job_id,
        passphrase: pass,
        scenario,
      });
      setExtractRes(res);
    });

  const handleSweep = () =>
    run("Running scenario resilience sweep...", async () => {
      const rows = [];
      for (const s of opts.scenarios) {
        rows.push(await call("/extract3", { job_id: job.job_id, passphrase: pass, scenario: s }));
        setSweepTable([...rows]);
      }
    });

  const imgProf = analysis?.profile?.image;
  const audProf = analysis?.profile?.audio;
  const vidProf = analysis?.profile?.video;
  const totalCap = analysis?.profile?.total_usable_capacity_bytes ?? 0;

  const secretBytes = new TextEncoder().encode(secret).length;
  const maxSecret = opts?.max_secret_bytes ?? 96;
  const encryptedBytes = secretBytes > 0 ? secretBytes + 28 : 0;
  const payloadValid =
    secretBytes > 0 && secretBytes <= maxSecret && pass.length > 0 && (allocMode === "erasure" || encryptedBytes <= (totalCap || 9999));

  const erasureOptions = (opts?.plans || []).filter((p) => !p.name.startsWith("markowitz"));
  const selectedErasureInfo = erasureOptions.find((p) => p.name === erasurePlan);

  const activePreviewRow = livePreview?.rows?.find((r) => {
    if (selectedStrategy !== "portfolio") return r.strategy_key === selectedStrategy;
    return r.strategy_key === "portfolio" && Math.abs((r.lambda_param ?? 0.5) - lambdaRisk) < 0.011;
  });

  const activeStratMeta = allStrategies.find((s) => s.key === selectedStrategy);

  // Build unified summary model for Right Rail (either live preview or completed embed job)
  let summary = null;
  if (job) {
    const hasBytes = Boolean(job.bytes_by_carrier);
    const bitsByCarrier = job.bits_by_carrier || {};
    const shares = job.shares || {};
    summary = {
      isEmbedded: true,
      title: job.strategy_used
        ? allStrategies.find((s) => s.key === job.strategy_used)?.name || job.strategy_used
        : job.plan.replace(/_/g, " "),
      modeLabel: `${job.k}-of-${job.n} (${job.bits_total} bits)`,
      rows: [
        {
          key: "image",
          label: "Image",
          bytes: hasBytes ? job.bytes_by_carrier.image : bitsByCarrier.image != null ? Math.round(bitsByCarrier.image / 8) : 0,
          bits: bitsByCarrier.image ?? 0,
          share: (shares.image ?? 0) * 100,
          cap: imgProf?.max_usable_payload_bytes,
          active: job.carriers.includes("image"),
        },
        {
          key: "audio",
          label: "Audio",
          bytes: hasBytes ? job.bytes_by_carrier.audio : bitsByCarrier.audio != null ? Math.round(bitsByCarrier.audio / 8) : 0,
          bits: bitsByCarrier.audio ?? 0,
          share: (shares.audio ?? 0) * 100,
          cap: audProf?.max_usable_payload_bytes,
          active: job.carriers.includes("audio"),
        },
        {
          key: "video",
          label: "Video",
          bytes: hasBytes ? job.bytes_by_carrier.video : bitsByCarrier.video != null ? Math.round(bitsByCarrier.video / 8) : 0,
          bits: bitsByCarrier.video ?? 0,
          share: (shares.video ?? 0) * 100,
          cap: vidProf?.max_usable_payload_bytes,
          active: job.carriers.includes("video"),
        },
      ],
      hasBytes,
      risk: job.portfolio_metadata?.unnormalized_variance ?? null,
    };
  } else if (allocMode === "portfolio" && activePreviewRow && activePreviewRow.status === "success") {
    summary = {
      isEmbedded: false,
      title: activeStratMeta?.name || selectedStrategy,
      modeLabel: `${encryptedBytes} B Frame`,
      rows: [
        { key: "image", label: "Image", bytes: activePreviewRow.image_bytes, share: activePreviewRow.share_image_pct, cap: imgProf?.max_usable_payload_bytes, active: true },
        { key: "audio", label: "Audio", bytes: activePreviewRow.audio_bytes, share: activePreviewRow.share_audio_pct, cap: audProf?.max_usable_payload_bytes, active: true },
        { key: "video", label: "Video", bytes: activePreviewRow.video_bytes, share: activePreviewRow.share_video_pct, cap: vidProf?.max_usable_payload_bytes, active: true },
      ],
      hasBytes: true,
      risk: activePreviewRow.modeled_risk_proxy,
    };
  }

  return (
    <div>
      <div className="page-intro">
        <h2 className="page-title">Multimodal Steganography Workbench</h2>
        <p className="page-lead">
          Encrypt a secret with AES-256-GCM and embed it across Image, Audio, and Video using either Markowitz optimization models or Erasure-Coding resilience plans.
        </p>
      </div>

      <div className="workbench-columns">
        {/* LEFT COLUMN: 3 Configuration Stages */}
        <div className="stage-stack">
          {/* STAGE 1: SELECT CARRIERS */}
          <section className="stage-section">
            <div className="stage-header">
              <h3 className="stage-title">
                <span className="stage-number">1</span>
                <span>Select Carriers</span>
              </h3>
              <span className="stage-hint">
                Total capacity: <span className="mono">{totalCap || "--"} bytes</span>
              </span>
            </div>

            <div className="stage-body">
              <div className="form-row">
                <div className="field">
                  <label className="field-label" htmlFor="wb-clip">
                    Media Carrier Set (CREMA-D Triad)
                  </label>
                  <select id="wb-clip" value={clip} onChange={(e) => setClip(e.target.value)}>
                    {clips.map((c) => (
                      <option key={c.clip_id} value={c.clip_id}>
                        {c.clip_id} ({c.emotion})
                      </option>
                    ))}
                  </select>
                </div>

                <div className="field">
                  <label className="field-label" htmlFor="wb-vmode">
                    Video Embedding Mode
                  </label>
                  <select id="wb-vmode" value={videoMode} onChange={(e) => setVideoMode(e.target.value)}>
                    <option value="standard">Standard 8x8 DCT Luma</option>
                    <option value="motion">Motion-Aware DCT Luma</option>
                  </select>
                </div>
              </div>

              <div className="carrier-grid">
                <div className="carrier-summary image">
                  <div className="carrier-modality" style={{ color: "var(--carrier-image)" }}>
                    <IconImage size={14} /> <span>Image</span>
                  </div>
                  <div className="carrier-capacity">{imgProf ? `${imgProf.max_usable_payload_bytes} B` : "--"}</div>
                  <div className="carrier-detail">
                    {clip ? `${clip}_still.png` : "No file"} &bull; {imgProf ? `PNG ${imgProf.width}x${imgProf.height}` : "PNG"}
                  </div>
                </div>

                <div className="carrier-summary audio">
                  <div className="carrier-modality" style={{ color: "var(--carrier-audio)" }}>
                    <IconAudio size={14} /> <span>Audio</span>
                  </div>
                  <div className="carrier-capacity">{audProf ? `${audProf.max_usable_payload_bytes} B` : "--"}</div>
                  <div className="carrier-detail">
                    {clip ? `${clip}.wav` : "No file"} &bull; {audProf ? `WAV ${audProf.sample_rate / 1000} kHz` : "WAV"}
                  </div>
                </div>

                <div className="carrier-summary video">
                  <div className="carrier-modality" style={{ color: "var(--carrier-video)" }}>
                    <IconVideo size={14} /> <span>Video</span>
                  </div>
                  <div className="carrier-capacity">{vidProf ? `${vidProf.max_usable_payload_bytes} B` : "--"}</div>
                  <div className="carrier-detail">
                    {clip ? `${clip}.mkv` : "No file"} &bull; {vidProf ? `FFV1 ${vidProf.num_frames}f` : "MKV"}
                  </div>
                </div>
              </div>

              <div className="disclosure">
                <button type="button" className="disclosure-toggle" onClick={() => setShowCarrierTech((v) => !v)}>
                  <span>Technical Details: Signal Complexity &amp; Capacity Overhead</span>
                  <IconChevron open={showCarrierTech} />
                </button>

                {showCarrierTech && analysis && (
                  <div className="disclosure-body">
                    <div className="table-scroll">
                      <table className="clean-table">
                        <thead>
                          <tr>
                            <th>Carrier</th>
                            <th>Complexity</th>
                            <th>Signal Features</th>
                            <th>Usable Net</th>
                          </tr>
                        </thead>
                        <tbody>
                          <tr>
                            <td>Image</td>
                            <td className="mono">{imgProf.complexity_score.toFixed(3)}</td>
                            <td className="mono">Lap {imgProf.laplacian_variance} | Edge {imgProf.edge_density}</td>
                            <td className="mono">{imgProf.max_usable_payload_bytes} B</td>
                          </tr>
                          <tr>
                            <td>Audio</td>
                            <td className="mono">{audProf.complexity_score.toFixed(3)}</td>
                            <td className="mono">RMS {audProf.rms_energy} | Diff {audProf.sample_diff_variance}</td>
                            <td className="mono">{audProf.max_usable_payload_bytes} B</td>
                          </tr>
                          <tr>
                            <td>Video</td>
                            <td className="mono">{vidProf.complexity_score.toFixed(3)}</td>
                            <td className="mono">Motion {vidProf.frame_diff_variance} | Lap {vidProf.keyframe_laplacian_variance}</td>
                            <td className="mono">{vidProf.max_usable_payload_bytes} B</td>
                          </tr>
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </section>

          {/* STAGE 2: ENTER PAYLOAD */}
          <section className="stage-section">
            <div className="stage-header">
              <h3 className="stage-title">
                <span className="stage-number">2</span>
                <span>Enter Payload</span>
              </h3>
              <span className="stage-hint">
                Encrypted frame: <span className="mono">{encryptedBytes} bytes</span>
              </span>
            </div>

            <div className="stage-body">
              <div className="form-row">
                <div className="field full">
                  <label className="field-label" htmlFor="wb-secret">
                    <span>Secret Message</span>
                    <span className="field-meta mono">
                      {secretBytes} / {maxSecret} bytes
                    </span>
                  </label>
                  <input
                    id="wb-secret"
                    type="text"
                    value={secret}
                    onChange={(e) => setSecret(e.target.value)}
                    maxLength={maxSecret}
                    placeholder="Enter secret message..."
                  />
                  {secretBytes === 0 && (
                    <span style={{ fontSize: 12.5, color: "var(--error)" }}>Secret message cannot be empty.</span>
                  )}
                </div>

                <div className="field full">
                  <label className="field-label" htmlFor="wb-pass">
                    <span>Encryption Passphrase (AES-256-GCM)</span>
                  </label>
                  <input
                    id="wb-pass"
                    type="text"
                    value={pass}
                    onChange={(e) => setPass(e.target.value)}
                    placeholder="Enter passphrase..."
                  />
                  {pass.length === 0 && (
                    <span style={{ fontSize: 12.5, color: "var(--error)" }}>A passphrase is required.</span>
                  )}
                </div>
              </div>
            </div>
          </section>

          {/* STAGE 3: CHOOSE ALLOCATION STRATEGY OR ERASURE PLAN */}
          <section className="stage-section">
            <div className="stage-header">
              <h3 className="stage-title">
                <span className="stage-number">3</span>
                <span>Choose Allocation &amp; Encoding Method</span>
              </h3>
              <span className="stage-hint">
                Active:{" "}
                <b>
                  {allocMode === "portfolio"
                    ? activeStratMeta?.name || selectedStrategy
                    : erasurePlan.replace(/_/g, " ").toUpperCase()}
                </b>
              </span>
            </div>

            <div className="stage-body">
              {/* Switch between 8 Allocation Models vs Original Erasure/Detector Plans */}
              <div className="mode-switch">
                <button
                  type="button"
                  className={`mode-btn ${allocMode === "portfolio" ? "selected" : ""}`}
                  onClick={() => {
                    setAllocMode("portfolio");
                    setJob(null);
                    setExtractRes(null);
                    setSweepTable(null);
                  }}
                >
                  <span className="mode-btn-title">Allocation Optimization (8 Models)</span>
                  <span className="mode-btn-sub">Fixed, Adaptive, Markowitz QP &amp; 5 baselines</span>
                </button>
                <button
                  type="button"
                  className={`mode-btn ${allocMode === "erasure" ? "selected" : ""}`}
                  onClick={() => {
                    setAllocMode("erasure");
                    setJob(null);
                    setExtractRes(null);
                    setSweepTable(null);
                  }}
                >
                  <span className="mode-btn-title">Erasure Coding &amp; Detector Risk Plans</span>
                  <span className="mode-btn-sub">2-of-3 parity, 3x replication, single-carrier, risk split</span>
                </button>
              </div>

              {allocMode === "portfolio" ? (
                <div>
                  {/* 3 Primary Highlighted Cards */}
                  <div className="strategy-trio">
                    {PRIMARY_STRATEGIES.map((s) => {
                      const active = selectedStrategy === s.key;
                      return (
                        <button
                          key={s.key}
                          type="button"
                          className={`strategy-option ${active ? "selected" : ""}`}
                          onClick={() => setSelectedStrategy(s.key)}
                        >
                          <div className="strategy-option-head">
                            <span className="strategy-option-title">{s.name}</span>
                            <span className="radio-dot" />
                          </div>
                          <span className="strategy-option-desc">{s.desc}</span>
                        </button>
                      );
                    })}
                  </div>

                  {/* Clean All-8 Strategy Dropdown directly accessible */}
                  <div className="field">
                    <label className="field-label" htmlFor="wb-all8-select">
                      <span>Allocation Method (All 8 Strategies)</span>
                      <span className="field-meta">{activeStratMeta?.paradigm}</span>
                    </label>
                    <select
                      id="wb-all8-select"
                      value={selectedStrategy}
                      onChange={(e) => setSelectedStrategy(e.target.value)}
                    >
                      {allStrategies.map((s) => (
                        <option key={s.key} value={s.key}>
                          {s.name} — {s.paradigm}
                        </option>
                      ))}
                    </select>
                  </div>

                  {activeStratMeta?.concentration_warning && (
                    <div className="notice warning">
                      <IconAlert />
                      <span>
                        Operational notice: <b>{activeStratMeta.name}</b> can place over 90% of the payload into one carrier,
                        increasing single-carrier statistical concentration.
                      </span>
                    </div>
                  )}

                  {selectedStrategy === "portfolio" && (
                    <div className="slider-panel">
                      <div className="field-label" style={{ marginBottom: 8 }}>
                        <span>Risk-Tolerance Parameter (&lambda;)</span>
                        <span className="mono" style={{ fontWeight: 600, color: "var(--blue)" }}>
                          &lambda; = {lambdaRisk.toFixed(2)}
                        </span>
                      </div>
                      <input
                        type="range"
                        min="0"
                        max="1"
                        step="0.05"
                        value={lambdaRisk}
                        onChange={(e) => setLambdaRisk(parseFloat(e.target.value))}
                      />
                      <div className="slider-endpoints">
                        <span>0.00 &mdash; Minimum modeled variance</span>
                        <span style={{ textAlign: "center" }}>0.50 &mdash; Balanced objective</span>
                        <span style={{ textAlign: "right" }}>1.00 &mdash; Capacity-proportional</span>
                      </div>
                    </div>
                  )}

                  {/* Expandable 8-Strategy Benchmark & Frontier */}
                  <div className="disclosure">
                    <button
                      type="button"
                      className="disclosure-toggle"
                      onClick={() => setShowAdvancedCompare((v) => !v)}
                    >
                      <span>Advanced Strategy Comparison (All 8 Models, Efficient Frontier &amp; Covariance)</span>
                      <IconChevron open={showAdvancedCompare} />
                    </button>

                    {showAdvancedCompare && (
                      <div className="disclosure-body">
                        <div style={{ marginBottom: 14 }}>
                          <button
                            type="button"
                            className="btn-secondary"
                            onClick={runComparison}
                            disabled={!!busy || !clip}
                          >
                            Compare All 8 Strategies
                          </button>
                        </div>

                        {compareData && (
                          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
                            <div className="table-scroll">
                              <table className="clean-table">
                                <thead>
                                  <tr>
                                    <th>Strategy</th>
                                    <th>I / A / V (B)</th>
                                    <th>Shares (%)</th>
                                    <th>Risk Proxy</th>
                                    <th>Status</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {compareData.rows.map((r, i) => (
                                    <tr key={i} className={r.is_novel ? "row-highlight" : ""}>
                                      <td style={{ fontWeight: r.is_novel ? 600 : 400 }}>{r.strategy_name}</td>
                                      <td className="mono">
                                        {r.image_bytes != null ? `${r.image_bytes} / ${r.audio_bytes} / ${r.video_bytes}` : "--"}
                                      </td>
                                      <td className="mono">
                                        {r.share_image_pct != null
                                          ? `${r.share_image_pct.toFixed(0)}% / ${r.share_audio_pct.toFixed(0)}% / ${r.share_video_pct.toFixed(0)}%`
                                          : "--"}
                                      </td>
                                      <td className="mono">
                                        {r.modeled_risk_proxy != null ? r.modeled_risk_proxy.toFixed(1) : "--"}
                                      </td>
                                      <td>
                                        {r.status !== "success" ? (
                                          <span className="status-tag error">N/A</span>
                                        ) : r.concentrated_over_90pct ? (
                                          <span className="status-tag warning">&gt;90% Conc.</span>
                                        ) : (
                                          <span className="status-tag success">Distributed</span>
                                        )}
                                      </td>
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>

                            <EfficientFrontierPlot
                              frontier={compareData.efficient_frontier}
                              compareRows={compareData.rows}
                              payloadBytes={compareData.payload_bytes}
                              lambdaVal={lambdaRisk}
                            />

                            <div className="table-scroll">
                              <table className="clean-table mono">
                                <thead>
                                  <tr>
                                    <th>Covariance &Sigma;</th>
                                    <th>Image</th>
                                    <th>Audio</th>
                                    <th>Video</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {compareData.covariance_matrix.map((row, rIdx) => (
                                    <tr key={rIdx}>
                                      <td style={{ fontWeight: 600 }}>{["Image", "Audio", "Video"][rIdx]}</td>
                                      {row.map((val, cIdx) => (
                                        <td key={cIdx}>{val.toFixed(3)}</td>
                                      ))}
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              ) : (
                <div>
                  <div className="field">
                    <label className="field-label" htmlFor="wb-erasure-select">
                      <span>Erasure / Fault-Tolerant &amp; Detector Plans</span>
                      <span className="field-meta">{erasureOptions.length} original plans</span>
                    </label>
                    <select
                      id="wb-erasure-select"
                      value={erasurePlan}
                      onChange={(e) => setErasurePlan(e.target.value)}
                    >
                      {erasureOptions.map((p) => (
                        <option key={p.name} value={p.name}>
                          {p.name.replace(/_/g, " ").toUpperCase()}
                        </option>
                      ))}
                    </select>
                  </div>

                  {selectedErasureInfo && (
                    <div className="notice info" style={{ marginTop: 12 }}>
                      <span>{selectedErasureInfo.description}</span>
                    </div>
                  )}
                </div>
              )}
            </div>
          </section>
        </div>

        {/* RIGHT COLUMN: Allocation Summary, Embedding & Extraction Results */}
        <aside className="summary-rail">
          <section className="stage-section">
            <div className="stage-header">
              <h3 className="stage-title">
                <span className="stage-number">4</span>
                <span>{job ? "Execution & Package" : "Summary & Embed"}</span>
              </h3>
              {job && <span className="stage-hint mono">ID: {job.job_id}</span>}
            </div>

            <div className="stage-body">
              {summary ? (
                <div style={{ marginBottom: 16 }}>
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      fontSize: 12.5,
                      color: "var(--text-secondary)",
                      marginBottom: 6,
                    }}
                  >
                    <span>{summary.isEmbedded ? `Completed: ${summary.title}` : `Preview: ${summary.title}`}</span>
                    <span className="mono">{summary.modeLabel}</span>
                  </div>

                  <div className="alloc-bar">
                    {summary.rows
                      .filter((r) => r.share > 0)
                      .map((r) => (
                        <div
                          key={r.key}
                          style={{
                            width: `${r.share}%`,
                            background: `var(--carrier-${r.key})`,
                          }}
                        />
                      ))}
                  </div>

                  <div className="alloc-legend" style={{ marginBottom: 12 }}>
                    {summary.rows
                      .filter((r) => r.active || r.share > 0)
                      .map((r) => (
                        <span key={r.key} className="legend-entry">
                          <span className="legend-swatch" style={{ background: `var(--carrier-${r.key})` }} />
                          <span>
                            {r.label} <span className="mono">{r.share.toFixed(0)}%</span>
                          </span>
                        </span>
                      ))}
                  </div>

                  <div className="table-scroll">
                    <table className="clean-table">
                      <thead>
                        <tr>
                          <th>Carrier</th>
                          <th>{summary.hasBytes ? "Payload (B)" : "Coded Bits"}</th>
                          <th>Share</th>
                          <th>Utilization</th>
                        </tr>
                      </thead>
                      <tbody>
                        {summary.rows.map((row) => (
                          <tr key={row.key}>
                            <td style={{ fontWeight: 500 }}>{row.label}</td>
                            <td className="mono">
                              {summary.hasBytes ? `${row.bytes} B` : row.bits ? `${row.bits} bits` : "0"}
                            </td>
                            <td className="mono">{row.share.toFixed(1)}%</td>
                            <td className="mono">
                              {row.cap ? `${((row.bytes / row.cap) * 100).toFixed(1)}%` : "--"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  {summary.risk != null && (
                    <div style={{ fontSize: 12.5, color: "var(--text-secondary)", marginTop: 8 }}>
                      Modeled variance (<span className="mono">bᵀ&Sigma;b</span>):{" "}
                      <span className="mono">{Number(summary.risk).toFixed(1)}</span>
                    </div>
                  )}
                </div>
              ) : (
                <div className="notice info" style={{ marginTop: 0, marginBottom: 16 }}>
                  <span>
                    <b>{erasurePlan.replace(/_/g, " ").toUpperCase()}</b> selected. Click below to encode Reed-Solomon
                    parity or detector-weighted fragments across carriers.
                  </span>
                </div>
              )}

              <button
                type="button"
                className="btn-primary"
                style={{ width: "100%" }}
                onClick={handleEmbed}
                disabled={!!busy || !clip || !payloadValid}
              >
                {busy && (busy.includes("Encrypting") || busy.includes("Embedding")) ? <span className="spinner" /> : null}
                <span>
                  {busy && (busy.includes("Encrypting") || busy.includes("Embedding"))
                    ? busy
                    : "Embed & Generate Package"}
                </span>
              </button>

              {err && (
                <div className="notice error">
                  <IconAlert />
                  <span>{err}</span>
                </div>
              )}

              {job && (
                <div style={{ marginTop: 18, paddingTop: 16, borderTop: "1px solid var(--border)" }}>
                  <ul className="process-list">
                    <li className="process-item">
                      <span className="step-indicator done"><IconCheck /></span>
                      <span>Payload encrypted (AES-256-GCM)</span>
                    </li>
                    <li className="process-item">
                      <span className="step-indicator done"><IconCheck /></span>
                      <span>
                        Partitioned &amp; embedded ({job.k}-of-{job.n} scheme)
                      </span>
                    </li>
                    <li className="process-item">
                      <span className="step-indicator done"><IconCheck /></span>
                      <span>Output carrier package generated</span>
                    </li>
                    <li className={`process-item ${extractRes ? "" : "pending"}`}>
                      <span
                        className={`step-indicator ${
                          extractRes == null ? "neutral" : extractRes.recovered ? "done" : "failed"
                        }`}
                      >
                        {extractRes == null ? "4" : extractRes.recovered ? <IconCheck /> : <IconX />}
                      </span>
                      <span>
                        {extractRes == null
                          ? "Extraction & recovery pending verification"
                          : extractRes.recovered
                          ? `Verified under '${extractRes.scenario}'`
                          : `Recovery failed under '${extractRes.scenario}'`}
                      </span>
                    </li>
                  </ul>

                  {job.risk_at_128_bits && (
                    <div className="table-scroll" style={{ marginTop: 12 }}>
                      <table className="clean-table">
                        <thead>
                          <tr>
                            <th>Carrier</th>
                            <th>Detector Risk @128b</th>
                            <th>Safe Capacity</th>
                          </tr>
                        </thead>
                        <tbody>
                          {job.carriers.map((k) => (
                            <tr key={k}>
                              <td>{k}</td>
                              <td className="mono">{fmt(job.risk_at_128_bits[k], 3)}</td>
                              <td className="mono">{job.safe_capacity_bits?.[k] ?? "--"} bits</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}

                  <div className="download-list">
                    {job.carriers.map((k) => (
                      <a key={k} className="download-link download-btn" href={`${API}/download3/${job.job_id}/${k}`} download>
                        <IconDownload /> {k.toUpperCase()}
                      </a>
                    ))}
                  </div>

                  {/* Verification & Attack Runner */}
                  <div style={{ marginTop: 16, paddingTop: 14, borderTop: "1px solid var(--border)" }}>
                    <div className="field" style={{ marginBottom: 10 }}>
                      <label className="field-label" htmlFor="wb-scenario">
                        Verify Extraction &amp; Attack Resilience
                      </label>
                      <select id="wb-scenario" value={scenario} onChange={(e) => setScenario(e.target.value)}>
                        {(opts?.scenarios || ["clean"]).map((s) => (
                          <option key={s} value={s}>
                            {s === "clean" ? "clean (Lossless round-trip verification)" : s}
                          </option>
                        ))}
                      </select>
                    </div>

                    <button
                      type="button"
                      className="btn-secondary"
                      style={{ width: "100%" }}
                      onClick={handleExtract}
                      disabled={!!busy}
                    >
                      Verify Extraction &amp; Decrypt
                    </button>

                    {extractRes && (
                      <div style={{ marginTop: 12 }}>
                        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                          <span className={`status-tag ${extractRes.recovered ? "success" : "error"}`}>
                            {extractRes.recovered ? <IconCheck /> : <IconX />}
                            <span>{extractRes.recovered ? "Recovered" : "Failed"}</span>
                          </span>
                          {Object.entries(extractRes.carrier_status).map(([k, st]) => (
                            <span
                              key={k}
                              className={`status-tag ${st === "ok" ? "success" : st === "unused" ? "" : "error"}`}
                            >
                              {k}: {st}
                            </span>
                          ))}
                        </div>
                        <div className="recovered-box">
                          {extractRes.recovered
                            ? extractRes.secret
                            : `Required ${extractRes.needed} surviving carriers out of ${extractRes.of}.`}
                        </div>
                      </div>
                    )}
                  </div>

                  <div className="disclosure">
                    <button type="button" className="disclosure-toggle" onClick={() => setShowResultTech((v) => !v)}>
                      <span>Technical Details: PSNR / SNR &amp; Attack Sweep</span>
                      <IconChevron open={showResultTech} />
                    </button>

                    {showResultTech && (
                      <div className="disclosure-body" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                        <div className="table-scroll">
                          <table className="clean-table">
                            <tbody>
                              <tr>
                                <td>Image PSNR</td>
                                <td className="mono">{fmt(job.quality.image_psnr_db)} dB</td>
                              </tr>
                              <tr>
                                <td>Audio SNR</td>
                                <td className="mono">{fmt(job.quality.snr_db)} dB</td>
                              </tr>
                              <tr>
                                <td>Video PSNR / SSIM</td>
                                <td className="mono">
                                  {fmt(job.quality.video_psnr_db)} dB / {fmt(job.quality.video_ssim, 3)}
                                </td>
                              </tr>
                            </tbody>
                          </table>
                        </div>

                        <button type="button" className="btn-secondary" onClick={handleSweep} disabled={!!busy}>
                          Run Full Attack Scenario Sweep
                        </button>

                        {sweepTable && (
                          <div className="table-scroll">
                            <table className="clean-table">
                              <thead>
                                <tr>
                                  <th>Scenario</th>
                                  <th>A / V / I</th>
                                  <th>Result</th>
                                </tr>
                              </thead>
                              <tbody>
                                {sweepTable.map((r) => (
                                  <tr key={r.scenario}>
                                    <td className="mono">{r.scenario}</td>
                                    <td className="mono">
                                      {["audio", "video", "image"]
                                        .map((k) =>
                                          r.carrier_status[k] === "ok"
                                            ? "OK"
                                            : r.carrier_status[k] === "unused"
                                            ? "0B"
                                            : r.carrier_status[k]
                                            ? "X"
                                            : "-"
                                        )
                                        .join(" / ")}
                                    </td>
                                    <td>
                                      <span className={`status-tag ${r.recovered ? "success" : "error"}`}>
                                        {r.recovered ? "OK" : "Fail"}
                                      </span>
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          </section>
        </aside>
      </div>
    </div>
  );
}
