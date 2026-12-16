import { useEffect, useState } from "react";
import { IconAlert, IconAudio, IconCheck, IconChevron, IconDownload, IconUpload, IconX } from "./components/Icons.jsx";

const API = import.meta.env.VITE_API || (import.meta.env.PROD ? "" : "http://127.0.0.1:8000");

async function post(path, form) {
  const r = await fetch(API + path, { method: "POST", body: form });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    const d = data.detail;
    throw new Error(typeof d === "string" ? d : JSON.stringify(d ?? data));
  }
  return data;
}

const STRENGTHS = [
  { id: "subtle", name: "Subtle (Delta = 0.50)", desc: "Lowest spectral shift; highest SNR for lossless WAV sharing" },
  { id: "balanced", name: "Balanced (Delta = 0.80)", desc: "Default trade-off between perceptual transparency and resilience" },
  { id: "robust", name: "Robust (Delta = 1.05)", desc: "Deeper QIM lattice spacing for channel noise and resampling" },
];

function WaveformBarChart({ series, color, label }) {
  if (!series || !series.length) return null;
  const w = 480;
  const h = 76;
  const mid = h / 2;
  const bw = w / series.length;
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
      <div style={{ fontSize: 12.5, fontWeight: 500, color: "var(--text-secondary)" }}>{label}</div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        style={{
          width: "100%",
          height: 76,
          background: "#FFFFFF",
          border: "1px solid var(--border)",
          borderRadius: 4,
        }}
      >
        <line x1={0} y1={mid} x2={w} y2={mid} stroke="#E2E8F0" strokeWidth={1} />
        {series.map((v, i) => {
          const amp = Math.max(1.5, Math.min(1, v) * (mid - 6));
          return (
            <rect
              key={i}
              x={i * bw + 0.4}
              y={mid - amp}
              width={Math.max(1, bw - 0.8)}
              height={amp * 2}
              fill={color}
              opacity={0.85}
            />
          );
        })}
      </svg>
    </div>
  );
}

export default function AudioStego() {
  const [opts, setOpts] = useState(null);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [secret, setSecret] = useState("Audio telemetry channel check 2026");
  const [pass, setPass] = useState("audio-key-2026");
  const [strength, setStrength] = useState("balanced");
  const [job, setJob] = useState(null);
  const [attack, setAttack] = useState("none");
  const [other, setOther] = useState(null);
  const [res, setRes] = useState(null);
  const [showResidual, setShowResidual] = useState(false);
  const [busy, setBusy] = useState("");
  const [err, setErr] = useState("");

  useEffect(() => {
    fetch(`${API}/audio/options`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d && setOpts(d))
      .catch(() => {});
  }, []);

  const handleFileChange = (e) => {
    const selected = e.target.files[0] ?? null;
    if (preview) URL.revokeObjectURL(preview);
    setFile(selected);
    setPreview(selected ? URL.createObjectURL(selected) : "");
    setJob(null);
    setRes(null);
  };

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

  const hide = () =>
    run("Embedding payload into STFT frequency bins...", async () => {
      setRes(null);
      const f = new FormData();
      f.append("file", file);
      f.append("secret", secret);
      f.append("passphrase", pass);
      f.append("strength", strength);
      setJob(await post("/audio/embed", f));
    });

  const recover = () =>
    run("Decoding audio STFT bins and verifying tag...", async () => {
      const f = new FormData();
      f.append("passphrase", pass);
      f.append("attack", attack);
      if (other) f.append("file", other);
      else f.append("job_id", job.job_id);
      setRes(await post("/audio/extract", f));
    });

  const audioUrl = (name) => `${API}/audio/file/${job.job_id}/${name}`;
  const maxSecret = opts?.max_secret_bytes ?? 80;
  const bytes = new TextEncoder().encode(secret).length;

  return (
    <div>
      <div className="page-intro">
        <h2 className="page-title">Audio Steganography (STFT-QIM)</h2>
        <p className="page-lead">
          Embed AES-256-GCM encrypted secrets into mid-band (1&ndash;4 kHz) STFT log-magnitudes of uploaded audio clips.
        </p>
      </div>

      <div className="stage-stack">
        <section className="stage-section">
          <div className="stage-header">
            <h3 className="stage-title">
              <span className="stage-number">1</span>
              <span>Select Cover Audio &amp; Payload</span>
            </h3>
          </div>

          <div className="stage-body">
            <div className="form-row">
              <div className="field full">
                <label className="field-label">
                  Cover Audio ({opts?.ffmpeg_available ? "WAV, FLAC, OGG, MP3, M4A" : "WAV, FLAC, OGG"} &mdash; at least 0.5s)
                </label>
                <div
                  onClick={() => document.getElementById("audio-upload").click()}
                  style={{
                    border: "1px dashed var(--border-strong)",
                    borderRadius: "var(--radius)",
                    padding: "20px",
                    textAlign: "center",
                    background: "var(--bg-subtle)",
                    cursor: "pointer",
                  }}
                >
                  <input
                    id="audio-upload"
                    type="file"
                    accept="audio/*"
                    style={{ display: "none" }}
                    onChange={handleFileChange}
                  />
                  {file ? (
                    <div
                      onClick={(e) => e.stopPropagation()}
                      style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 10 }}
                    >
                      <audio controls src={preview} style={{ width: "100%", maxWidth: 460 }} />
                      <span
                        onClick={() => document.getElementById("audio-upload").click()}
                        style={{ fontSize: 13, color: "var(--text-secondary)", cursor: "pointer" }}
                      >
                        <IconAudio size={13} /> <b>{file.name}</b> ({(file.size / 1024).toFixed(1)} KB) &mdash; Click to change audio
                      </span>
                    </div>
                  ) : (
                    <div style={{ padding: "10px 0", color: "var(--text-secondary)" }}>
                      <div style={{ marginBottom: 6 }}><IconUpload /></div>
                      <div style={{ fontSize: 13.5, fontWeight: 500, color: "var(--text-primary)" }}>
                        Click to upload cover audio
                      </div>
                    </div>
                  )}
                </div>
              </div>

              <div className="field full">
                <label className="field-label" htmlFor="aud-secret">
                  <span>Secret Message</span>
                  <span className="field-meta mono">{bytes} / {maxSecret} bytes</span>
                </label>
                <input id="aud-secret" type="text" value={secret} onChange={(e) => setSecret(e.target.value)} />
              </div>

              <div className="field">
                <label className="field-label" htmlFor="aud-pass">Passphrase</label>
                <input id="aud-pass" type="text" value={pass} onChange={(e) => setPass(e.target.value)} />
              </div>

              <div className="field">
                <label className="field-label" htmlFor="aud-strength">STFT QIM Profile</label>
                <select id="aud-strength" value={strength} onChange={(e) => setStrength(e.target.value)}>
                  {STRENGTHS.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.name} &mdash; {s.desc}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="actions-bar" style={{ marginTop: 18 }}>
              <button
                type="button"
                className="btn-primary"
                onClick={hide}
                disabled={!!busy || !file || !secret || !pass || bytes > maxSecret}
              >
                {busy && busy.includes("Embedding") ? <span className="spinner" /> : null}
                <span>{busy && busy.includes("Embedding") ? busy : "Embed in Audio"}</span>
              </button>
            </div>

            {err && (
              <div className="notice error">
                <IconAlert />
                <span>{err}</span>
              </div>
            )}
          </div>
        </section>

        {job && (
          <section className="stage-section">
            <div className="stage-header">
              <h3 className="stage-title">
                <span className="stage-number">2</span>
                <span>Audio Comparison &amp; Signal Quality</span>
              </h3>
              <span className="stage-hint mono">
                {job.duration_s}s @ {job.sample_rate / 1000} kHz mono
              </span>
            </div>

            <div className="stage-body">
              <div className="photo-compare-grid">
                <div className="photo-frame" style={{ padding: 14 }}>
                  <audio controls src={audioUrl("original")} style={{ width: "100%" }} />
                  <div style={{ marginTop: 10 }}>
                    <WaveformBarChart series={job.waveform?.orig} color="#475569" label="Original Cover Envelope" />
                  </div>
                </div>
                <div className="photo-frame" style={{ padding: 14 }}>
                  <audio controls src={audioUrl("stego")} style={{ width: "100%" }} />
                  <div style={{ marginTop: 10 }}>
                    <WaveformBarChart series={job.waveform?.stego} color="#2B5CA5" label="Stego Output Envelope" />
                  </div>
                </div>
              </div>

              <div className="metrics-strip" style={{ marginTop: 16 }}>
                <div className="metric-item">
                  <div className="metric-name">Audio SNR</div>
                  <div className="metric-value">{job.snr_db.toFixed(2)} dB</div>
                </div>
                <div className="metric-item">
                  <div className="metric-name">QIM Step (&Delta;)</div>
                  <div className="metric-value">{job.delta}</div>
                </div>
                <div className="metric-item">
                  <div className="metric-name">Bit Repetitions</div>
                  <div className="metric-value">{job.reps}x ({job.bits} bits)</div>
                </div>
              </div>

              <div className="download-list">
                <a className="download-btn" href={audioUrl("stego")} download="stego_audio.wav">
                  <IconDownload /> Download Lossless Stego WAV
                </a>
              </div>

              <div className="disclosure">
                <button
                  type="button"
                  className="disclosure-toggle"
                  onClick={() => setShowResidual((v) => !v)}
                >
                  <span>Technical Details: 20x Amplified Acoustic Difference Envelope</span>
                  <IconChevron open={showResidual} />
                </button>
                {showResidual && (
                  <div className="disclosure-body">
                    <WaveformBarChart
                      series={job.waveform?.residual_20x}
                      color="#D97706"
                      label="Absolute Sample Difference |Stego - Cover| (20x Gain)"
                    />
                  </div>
                )}
              </div>
            </div>
          </section>
        )}

        {job && (
          <section className="stage-section">
            <div className="stage-header">
              <h3 className="stage-title">
                <span className="stage-number">3</span>
                <span>Extraction &amp; Channel Resilience Test</span>
              </h3>
            </div>

            <div className="stage-body">
              <div className="form-row">
                <div className="field">
                  <label className="field-label" htmlFor="aud-attack">Simulated Channel / Degradation</label>
                  <select id="aud-attack" value={attack} onChange={(e) => setAttack(e.target.value)}>
                    {(opts?.attacks || [{ id: "none", label: "None (Lossless WAV)" }]).map((a) => (
                      <option key={a.id} value={a.id}>
                        {a.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field">
                  <label className="field-label" htmlFor="aud-ext">Or Upload External Audio</label>
                  <input
                    id="aud-ext"
                    type="file"
                    accept="audio/*"
                    style={{ padding: "6px 10px" }}
                    onChange={(e) => setOther(e.target.files[0] ?? null)}
                  />
                </div>
              </div>

              <div className="actions-bar" style={{ marginTop: 16 }}>
                <button type="button" className="btn-secondary" onClick={recover} disabled={!!busy || !pass}>
                  {busy && busy.includes("Decoding") ? "Decoding..." : "Extract & Verify Secret"}
                </button>
              </div>

              {res && (
                <div style={{ marginTop: 14 }}>
                  <span className={`status-tag ${res.recovered ? "success" : "error"}`}>
                    {res.recovered ? <IconCheck /> : <IconX />}
                    <span>{res.recovered ? "Secret Recovered & Verified" : "Recovery Failed"}</span>
                  </span>

                  {res.recovered ? (
                    <div className="recovered-box">{res.secret}</div>
                  ) : (
                    <p style={{ fontSize: 13.5, color: "var(--text-secondary)", marginTop: 8 }}>
                      Incorrect passphrase or channel distortion exceeded Reed-Solomon error-correction budget.
                    </p>
                  )}
                </div>
              )}
            </div>
          </section>
        )}
      </div>
    </div>
  );
}
