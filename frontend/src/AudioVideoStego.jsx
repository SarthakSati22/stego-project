import { useEffect, useState } from "react";
import { IconAlert, IconCheck, IconChevron, IconDownload, IconX } from "./components/Icons.jsx";

const API = import.meta.env.VITE_API || (import.meta.env.PROD ? "" : "http://127.0.0.1:8000");

async function api(path, body) {
  const res = await fetch(
    API + path,
    body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined
  );
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = data.detail;
    throw new Error(typeof d === "string" ? d : JSON.stringify(d) || res.statusText);
  }
  return data;
}

const fmt = (x, d = 1) => (x == null ? "--" : Number(x).toFixed(d));

export default function AudioVideoStego({ onApiStatus }) {
  const [opts, setOpts] = useState({ strategies: [], channels: [] });
  const [clips, setClips] = useState([]);
  const [clip, setClip] = useState("");
  const [strategy, setStrategy] = useState("");
  const [secret, setSecret] = useState("Confidential dual-carrier payload");
  const [pass, setPass] = useState("av-passphrase-2026");

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [res, setRes] = useState(null);

  const [channel, setChannel] = useState("none");
  const [pass2, setPass2] = useState("av-passphrase-2026");
  const [exBusy, setExBusy] = useState(false);
  const [exErr, setExErr] = useState("");
  const [out, setOut] = useState(null);
  const [showDetectors, setShowDetectors] = useState(false);

  useEffect(() => {
    Promise.all([api("/options"), api("/clips?split=test&limit=40")])
      .then(([o, c]) => {
        setOpts(o);
        setClips(c);
        if (c.length > 0) setClip(c[0].clip_id);
        setStrategy(o.strategies.includes("adaptive_with_feedback") ? "adaptive_with_feedback" : o.strategies[0] ?? "");
        setChannel(o.channels.includes("none") ? "none" : o.channels[0] ?? "none");
        if (onApiStatus) onApiStatus(true);
      })
      .catch((e) => {
        setError(`Cannot connect to backend (${e.message}).`);
        if (onApiStatus) onApiStatus(false);
      });
  }, [onApiStatus]);

  async function hide() {
    setError("");
    setBusy(true);
    try {
      const r = await api("/embed", { clip_id: clip, secret, passphrase: pass, strategy });
      setRes(r);
      setPass2(pass);
      setOut(null);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  async function extract() {
    setExErr("");
    setOut(null);
    setExBusy(true);
    try {
      setOut(await api("/extract", { job_id: res.job_id, passphrase: pass2, channel }));
    } catch (e) {
      setExErr(e.message);
    } finally {
      setExBusy(false);
    }
  }

  const c = res?.detection_clean;
  const s = res?.detection_stego;
  const audioPct = res ? ((res.bits_audio / res.bits) * 100).toFixed(1) : 50;
  const videoPct = res ? ((res.bits_video / res.bits) * 100).toFixed(1) : 50;

  return (
    <div>
      <div className="page-intro">
        <h2 className="page-title">Audio &amp; Video Embedding</h2>
        <p className="page-lead">
          Hide encrypted payloads using transform-domain STFT audio QIM and 8x8 DCT video QIM across synchronized clips.
        </p>
      </div>

      <div className="stage-stack">
        {/* Stage 1 & 2: Configure & Embed */}
        <section className="stage-section">
          <div className="stage-header">
            <h3 className="stage-title">
              <span className="stage-number">1</span>
              <span>Carrier Selection &amp; Payload</span>
            </h3>
          </div>

          <div className="stage-body">
            <div className="form-row">
              <div className="field">
                <label className="field-label" htmlFor="av-clip">Source Media Clip</label>
                <select id="av-clip" value={clip} onChange={(e) => setClip(e.target.value)}>
                  {clips.map((x) => (
                    <option key={x.clip_id} value={x.clip_id}>
                      {x.clip_id} ({x.emotion})
                    </option>
                  ))}
                </select>
              </div>

              <div className="field">
                <label className="field-label" htmlFor="av-strat">Allocation Method</label>
                <select id="av-strat" value={strategy} onChange={(e) => setStrategy(e.target.value)}>
                  {opts.strategies.map((x) => (
                    <option key={x} value={x}>
                      {x.replace(/_/g, " ")}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field full">
                <label className="field-label" htmlFor="av-secret">
                  <span>Secret Message</span>
                  <span className="field-meta mono">{secret.length} / 128 chars</span>
                </label>
                <input
                  id="av-secret"
                  type="text"
                  maxLength={128}
                  value={secret}
                  onChange={(e) => setSecret(e.target.value)}
                />
              </div>

              <div className="field full">
                <label className="field-label" htmlFor="av-pass">Passphrase (AES-256-GCM)</label>
                <input id="av-pass" type="text" value={pass} onChange={(e) => setPass(e.target.value)} />
              </div>
            </div>

            <div className="actions-bar" style={{ marginTop: 18 }}>
              <button type="button" className="btn-primary" onClick={hide} disabled={busy || !clip || !secret || !pass}>
                {busy ? <span className="spinner" /> : null}
                <span>{busy ? "Embedding..." : "Embed in Audio & Video"}</span>
              </button>
            </div>

            {error && (
              <div className="notice error">
                <IconAlert />
                <span>{error}</span>
              </div>
            )}
          </div>
        </section>

        {/* Results */}
        {res && (
          <section className="stage-section">
            <div className="stage-header">
              <h3 className="stage-title">
                <span className="stage-number">2</span>
                <span>Allocation &amp; Quality Measurements</span>
              </h3>
              <span className="stage-hint mono">
                Total encoded: {res.bits} bits
              </span>
            </div>

            <div className="stage-body">
              <div style={{ marginBottom: 18 }}>
                <div className="alloc-bar">
                  <div style={{ width: `${audioPct}%`, background: "var(--carrier-audio)" }} />
                  <div style={{ width: `${videoPct}%`, background: "var(--carrier-video)" }} />
                </div>
                <div className="alloc-legend">
                  <span className="legend-entry">
                    <span className="legend-swatch" style={{ background: "var(--carrier-audio)" }} />
                    <span>Audio: <span className="mono">{res.bits_audio} bits ({audioPct}%)</span></span>
                  </span>
                  <span className="legend-entry">
                    <span className="legend-swatch" style={{ background: "var(--carrier-video)" }} />
                    <span>Video: <span className="mono">{res.bits_video} bits ({videoPct}%)</span></span>
                  </span>
                </div>
              </div>

              <div className="metrics-strip">
                <div className="metric-item">
                  <div className="metric-name">Audio SNR</div>
                  <div className="metric-value">{fmt(res.quality.snr_db)} dB</div>
                </div>
                <div className="metric-item">
                  <div className="metric-name">Video PSNR</div>
                  <div className="metric-value">{fmt(res.quality.psnr_db)} dB</div>
                </div>
                <div className="metric-item">
                  <div className="metric-name">Video SSIM</div>
                  <div className="metric-value">{fmt(res.quality.ssim, 3)}</div>
                </div>
              </div>

              <div className="download-list">
                <a className="download-btn" href={`${API}/download/${res.job_id}/audio`} download>
                  <IconDownload /> Download Stego Audio (.wav)
                </a>
                <a className="download-btn" href={`${API}/download/${res.job_id}/video`} download>
                  <IconDownload /> Download Stego Video (.mkv)
                </a>
              </div>

              {c && s && (
                <div className="disclosure">
                  <button
                    type="button"
                    className="disclosure-toggle"
                    onClick={() => setShowDetectors((v) => !v)}
                  >
                    <span>Technical Details: Multimodal Detector Risk Scores</span>
                    <IconChevron open={showDetectors} />
                  </button>
                  {showDetectors && (
                    <div className="disclosure-body">
                      <div className="table-scroll">
                        <table className="clean-table">
                          <thead>
                            <tr>
                              <th>Detector</th>
                              <th>Cover Score</th>
                              <th>Stego Score</th>
                            </tr>
                          </thead>
                          <tbody>
                            <tr>
                              <td>Audio (STFT Residuals)</td>
                              <td className="mono">{c.audio.toFixed(3)}</td>
                              <td className="mono">{s.audio.toFixed(3)}</td>
                            </tr>
                            <tr>
                              <td>Video (DCT Residuals)</td>
                              <td className="mono">{c.video.toFixed(3)}</td>
                              <td className="mono">{s.video.toFixed(3)}</td>
                            </tr>
                            <tr>
                              <td>Joint Late-Fusion</td>
                              <td className="mono">{c.fused.toFixed(3)}</td>
                              <td className="mono">{s.fused.toFixed(3)}</td>
                            </tr>
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </section>
        )}

        {/* Extraction & Attack Testing */}
        {res && (
          <section className="stage-section">
            <div className="stage-header">
              <h3 className="stage-title">
                <span className="stage-number">3</span>
                <span>Extraction &amp; Channel Resilience</span>
              </h3>
            </div>

            <div className="stage-body">
              <div className="form-row">
                <div className="field">
                  <label className="field-label" htmlFor="av-chan">Channel / Attack Simulation</label>
                  <select id="av-chan" value={channel} onChange={(e) => setChannel(e.target.value)}>
                    {opts.channels.map((x) => (
                      <option key={x} value={x}>
                        {x}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field">
                  <label className="field-label" htmlFor="av-pass2">Decryption Passphrase</label>
                  <input id="av-pass2" type="text" value={pass2} onChange={(e) => setPass2(e.target.value)} />
                </div>
              </div>

              <div className="actions-bar" style={{ marginTop: 16 }}>
                <button type="button" className="btn-secondary" onClick={extract} disabled={exBusy}>
                  {exBusy ? "Extracting..." : "Extract & Verify Secret"}
                </button>
              </div>

              {exErr && (
                <div className="notice error">
                  <IconAlert />
                  <span>{exErr}</span>
                </div>
              )}

              {out && (
                <div style={{ marginTop: 14 }}>
                  <span className={`status-tag ${out.recovered ? "success" : "error"}`}>
                    {out.recovered ? <IconCheck /> : <IconX />}
                    <span>{out.recovered ? "Recovered & Verified" : "Recovery Failed"}</span>
                  </span>
                  <div className="recovered-box">
                    {out.recovered ? out.secret : "Decryption failed: channel errors exceeded ECC parity or passphrase mismatch."}
                  </div>
                </div>
              )}
            </div>
          </section>
        )}
      </div>
    </div>
  );
}
