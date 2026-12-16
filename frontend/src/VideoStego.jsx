import { useEffect, useState } from "react";
import { IconAlert, IconCheck, IconChevron, IconDownload, IconUpload, IconVideo, IconX } from "./components/Icons.jsx";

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
  { id: "subtle", name: "Subtle (Delta = 32)", desc: "Lowest DCT coefficient modification; maximum frame PSNR" },
  { id: "balanced", name: "Balanced (Delta = 64)", desc: "Default trade-off between perceptual quality and resilience" },
  { id: "robust", name: "Robust (Delta = 96)", desc: "Strongest QIM lattice spacing for compression endurance" },
];

export default function VideoStego() {
  const [opts, setOpts] = useState(null);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [videoPlayable, setVideoPlayable] = useState(true);
  const [secret, setSecret] = useState("Video stream telemetry check 2026");
  const [pass, setPass] = useState("video-key-2026");
  const [mode, setMode] = useState("standard");
  const [strength, setStrength] = useState("balanced");
  const [job, setJob] = useState(null);
  const [attack, setAttack] = useState("none");
  const [other, setOther] = useState(null);
  const [res, setRes] = useState(null);
  const [showResidual, setShowResidual] = useState(false);
  const [busy, setBusy] = useState("");
  const [err, setErr] = useState("");

  useEffect(() => {
    fetch(`${API}/video/options`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d && setOpts(d))
      .catch(() => {});
  }, []);

  const handleFileChange = (e) => {
    const selected = e.target.files[0] ?? null;
    if (preview) URL.revokeObjectURL(preview);
    setFile(selected);
    setPreview(selected ? URL.createObjectURL(selected) : "");
    setVideoPlayable(!selected?.name?.toLowerCase().endsWith(".mkv"));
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
    run("Embedding payload into 8x8 luma DCT coefficients...", async () => {
      setRes(null);
      const f = new FormData();
      f.append("file", file);
      f.append("secret", secret);
      f.append("passphrase", pass);
      f.append("mode", mode);
      f.append("strength", strength);
      setJob(await post("/video/embed", f));
    });

  const recover = () =>
    run("Decoding video frames and checking Reed-Solomon parity...", async () => {
      const f = new FormData();
      f.append("passphrase", pass);
      f.append("attack", attack);
      if (other) f.append("file", other);
      else f.append("job_id", job.job_id);
      setRes(await post("/video/extract", f));
    });

  const fileUrl = (name) => `${API}/video/file/${job.job_id}/${name}`;
  const maxSecret = opts?.max_secret_bytes ?? 80;
  const bytes = new TextEncoder().encode(secret).length;

  return (
    <div>
      <div className="page-intro">
        <h2 className="page-title">Video Steganography (DCT-QIM)</h2>
        <p className="page-lead">
          Embed AES-256-GCM encrypted secrets across 8x8 luma DCT coefficients of uploaded video clips using Standard or Motion-Aware targeting.
        </p>
      </div>

      <div className="stage-stack">
        <section className="stage-section">
          <div className="stage-header">
            <h3 className="stage-title">
              <span className="stage-number">1</span>
              <span>Select Cover Video &amp; Payload</span>
            </h3>
          </div>

          <div className="stage-body">
            <div className="form-row">
              <div className="field full">
                <label className="field-label">Cover Video (MP4, MKV, AVI, MOV, WEBM &mdash; minimum 4 frames, 64x64 px)</label>
                <div
                  onClick={() => document.getElementById("video-upload").click()}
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
                    id="video-upload"
                    type="file"
                    accept="video/*,.mkv"
                    style={{ display: "none" }}
                    onChange={handleFileChange}
                  />
                  {file ? (
                    <div
                      onClick={(e) => e.stopPropagation()}
                      style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 8 }}
                    >
                      {videoPlayable ? (
                        <video
                          controls
                          src={preview}
                          onError={() => setVideoPlayable(false)}
                          style={{
                            maxHeight: 200,
                            maxWidth: "100%",
                            borderRadius: "4px",
                            border: "1px solid var(--border)",
                            background: "#0F172A",
                          }}
                        />
                      ) : (
                        <div style={{ padding: "8px 14px", color: "var(--text-primary)", fontWeight: 500 }}>
                          <IconVideo size={18} /> Video container ready for luma frame extraction
                        </div>
                      )}
                      <span
                        onClick={() => document.getElementById("video-upload").click()}
                        style={{ fontSize: 13, color: "var(--text-secondary)", cursor: "pointer" }}
                      >
                        <b>{file.name}</b> ({(file.size / 1024).toFixed(1)} KB) &mdash; Click to change video
                      </span>
                    </div>
                  ) : (
                    <div style={{ padding: "10px 0", color: "var(--text-secondary)" }}>
                      <div style={{ marginBottom: 6 }}><IconUpload /></div>
                      <div style={{ fontSize: 13.5, fontWeight: 500, color: "var(--text-primary)" }}>
                        Click to upload cover video
                      </div>
                    </div>
                  )}
                </div>
              </div>

              <div className="field full">
                <label className="field-label" htmlFor="vid-secret">
                  <span>Secret Message</span>
                  <span className="field-meta mono">{bytes} / {maxSecret} bytes</span>
                </label>
                <input id="vid-secret" type="text" value={secret} onChange={(e) => setSecret(e.target.value)} />
              </div>

              <div className="field">
                <label className="field-label" htmlFor="vid-pass">Passphrase</label>
                <input id="vid-pass" type="text" value={pass} onChange={(e) => setPass(e.target.value)} />
              </div>

              <div className="field">
                <label className="field-label" htmlFor="vid-mode">DCT Targeting Mode</label>
                <select id="vid-mode" value={mode} onChange={(e) => setMode(e.target.value)}>
                  <option value="standard">Standard 8x8 DCT Luma (All frames)</option>
                  <option value="motion">Motion-Aware DCT Luma (Top 30% moving blocks)</option>
                </select>
              </div>

              <div className="field full">
                <label className="field-label" htmlFor="vid-strength">QIM Step Profile</label>
                <select id="vid-strength" value={strength} onChange={(e) => setStrength(e.target.value)}>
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
                <span>{busy && busy.includes("Embedding") ? busy : "Embed in Video"}</span>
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
                <span>Keyframe Comparison &amp; Video Quality</span>
              </h3>
              <span className="stage-hint mono">
                {job.frames} frames ({job.width}x{job.height} @ {job.fps} fps)
              </span>
            </div>

            <div className="stage-body">
              <div className="photo-compare-grid">
                <div className="photo-frame">
                  <img src={fileUrl("orig_frame")} alt="Original Video Keyframe" />
                  <div className="photo-caption">Original Cover Frame (#{job.keyframe_index + 1})</div>
                </div>
                <div className="photo-frame">
                  <img src={fileUrl("stego_frame")} alt="Stego Output Keyframe" />
                  <div className="photo-caption">Stego Output Frame (#{job.keyframe_index + 1})</div>
                </div>
              </div>

              <div className="metrics-strip" style={{ marginTop: 16 }}>
                <div className="metric-item">
                  <div className="metric-name">Video PSNR</div>
                  <div className="metric-value">{job.psnr_db.toFixed(2)} dB</div>
                </div>
                <div className="metric-item">
                  <div className="metric-name">Mean SSIM</div>
                  <div className="metric-value">{job.ssim.toFixed(4)}</div>
                </div>
                <div className="metric-item">
                  <div className="metric-name">Bit Repetitions</div>
                  <div className="metric-value">{job.reps}x ({job.bits} bits)</div>
                </div>
              </div>

              <div className="download-list">
                <a className="download-btn" href={fileUrl("stego")} download="stego_video.mkv">
                  <IconDownload /> Download Lossless Stego Video (.mkv)
                </a>
              </div>

              <div className="disclosure">
                <button
                  type="button"
                  className="disclosure-toggle"
                  onClick={() => setShowResidual((v) => !v)}
                >
                  <span>Technical Details: 20x Amplified Keyframe Difference Map</span>
                  <IconChevron open={showResidual} />
                </button>
                {showResidual && (
                  <div className="disclosure-body">
                    <div className="photo-frame" style={{ maxWidth: 460 }}>
                      <img src={fileUrl("diff_frame")} alt="20x Residual Frame Map" />
                      <div className="photo-caption">Absolute Luminance Difference (20x Gain)</div>
                    </div>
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
                  <label className="field-label" htmlFor="vid-attack">Simulated Channel / Degradation</label>
                  <select id="vid-attack" value={attack} onChange={(e) => setAttack(e.target.value)}>
                    {(opts?.attacks || [{ id: "none", label: "None (Lossless MKV FFV1)" }]).map((a) => (
                      <option key={a.id} value={a.id}>
                        {a.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field">
                  <label className="field-label" htmlFor="vid-ext">Or Upload External Video</label>
                  <input
                    id="vid-ext"
                    type="file"
                    accept="video/*,.mkv"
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
