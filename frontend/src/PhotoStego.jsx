import { useState } from "react";
import { IconAlert, IconCheck, IconChevron, IconDownload, IconUpload, IconX } from "./components/Icons.jsx";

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
  { id: "subtle", name: "Subtle (Delta = 16)", desc: "Lowest pixel modification; for uncompressed PNG channels" },
  { id: "balanced", name: "Balanced (Delta = 32)", desc: "Default trade-off between visual fidelity and standard sharing" },
  { id: "robust", name: "Robust (Delta = 64)", desc: "Tolerates aggressive JPEG re-compression down to Q30" },
];

export default function PhotoStego() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [secret, setSecret] = useState("Coordinates: 37.7749, -122.4194");
  const [pass, setPass] = useState("photo-key-2026");
  const [strength, setStrength] = useState("balanced");
  const [job, setJob] = useState(null);
  const [quality, setQuality] = useState("75");
  const [other, setOther] = useState(null);
  const [res, setRes] = useState(null);
  const [showResidual, setShowResidual] = useState(false);
  const [busy, setBusy] = useState("");
  const [err, setErr] = useState("");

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
    run("Embedding payload into luminance DCT blocks...", async () => {
      setRes(null);
      const f = new FormData();
      f.append("file", file);
      f.append("secret", secret);
      f.append("passphrase", pass);
      f.append("strength", strength);
      setJob(await post("/photo/embed", f));
    });

  const recover = () =>
    run("Decoding image and checking Reed-Solomon parity...", async () => {
      const f = new FormData();
      f.append("passphrase", pass);
      f.append("jpeg_quality", quality);
      if (other) f.append("file", other);
      else f.append("job_id", job.job_id);
      setRes(await post("/photo/extract", f));
    });

  const imgUrl = (name) => `${API}/photo/file/${job.job_id}/${name}`;
  const bytes = new TextEncoder().encode(secret).length;

  return (
    <div>
      <div className="page-intro">
        <h2 className="page-title">Image Steganography (Dithered QIM)</h2>
        <p className="page-lead">
          Embed AES-256-GCM encrypted secrets into the luminance (Y) channel of photographs using key-seeded dither modulation.
        </p>
      </div>

      <div className="stage-stack">
        {/* Upload & Input Section */}
        <section className="stage-section">
          <div className="stage-header">
            <h3 className="stage-title">
              <span className="stage-number">1</span>
              <span>Select Cover Photo &amp; Payload</span>
            </h3>
          </div>

          <div className="stage-body">
            <div className="form-row">
              <div className="field full">
                <label className="field-label">Cover Image (PNG, JPEG, BMP, WEBP &mdash; minimum 200x200 px)</label>
                <div
                  onClick={() => document.getElementById("photo-upload").click()}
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
                    id="photo-upload"
                    type="file"
                    accept="image/*"
                    style={{ display: "none" }}
                    onChange={handleFileChange}
                  />
                  {preview ? (
                    <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 8 }}>
                      <img
                        src={preview}
                        alt="Selected cover"
                        style={{ maxHeight: 190, maxWidth: "100%", borderRadius: "4px", border: "1px solid var(--border)" }}
                      />
                      <span style={{ fontSize: 13, color: "var(--text-secondary)" }}>
                        <b>{file.name}</b> ({(file.size / 1024).toFixed(1)} KB) &mdash; Click to change image
                      </span>
                    </div>
                  ) : (
                    <div style={{ padding: "10px 0", color: "var(--text-secondary)" }}>
                      <div style={{ marginBottom: 6 }}><IconUpload /></div>
                      <div style={{ fontSize: 13.5, fontWeight: 500, color: "var(--text-primary)" }}>
                        Click to upload cover image
                      </div>
                    </div>
                  )}
                </div>
              </div>

              <div className="field full">
                <label className="field-label" htmlFor="ph-secret">
                  <span>Secret Message</span>
                  <span className="field-meta mono">{bytes} / 100 bytes</span>
                </label>
                <input id="ph-secret" type="text" value={secret} onChange={(e) => setSecret(e.target.value)} />
              </div>

              <div className="field">
                <label className="field-label" htmlFor="ph-pass">Passphrase</label>
                <input id="ph-pass" type="text" value={pass} onChange={(e) => setPass(e.target.value)} />
              </div>

              <div className="field">
                <label className="field-label" htmlFor="ph-strength">QIM Step Profile</label>
                <select id="ph-strength" value={strength} onChange={(e) => setStrength(e.target.value)}>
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
                disabled={!!busy || !file || !secret || !pass || bytes > 100}
              >
                {busy && busy.includes("Embedding") ? <span className="spinner" /> : null}
                <span>{busy && busy.includes("Embedding") ? busy : "Embed in Image"}</span>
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

        {/* Large Inspection Workspace */}
        {job && (
          <section className="stage-section">
            <div className="stage-header">
              <h3 className="stage-title">
                <span className="stage-number">2</span>
                <span>Visual Comparison &amp; Quality Measurements</span>
              </h3>
              <span className="stage-hint mono">
                {job.width} x {job.height} px
              </span>
            </div>

            <div className="stage-body">
              <div className="photo-compare-grid">
                <div className="photo-frame">
                  <img src={imgUrl("original")} alt="Original Cover" />
                  <div className="photo-caption">Original Cover Image</div>
                </div>
                <div className="photo-frame">
                  <img src={imgUrl("stego")} alt="Stego Output" />
                  <div className="photo-caption">Stego Output Image</div>
                </div>
              </div>

              <div className="metrics-strip" style={{ marginTop: 16 }}>
                <div className="metric-item">
                  <div className="metric-name">Image PSNR</div>
                  <div className="metric-value">{job.psnr_db.toFixed(2)} dB</div>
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
                <a className="download-btn" href={imgUrl("stego")} download="stego_photo.png">
                  <IconDownload /> Download Lossless Stego PNG
                </a>
              </div>

              <div className="disclosure">
                <button
                  type="button"
                  className="disclosure-toggle"
                  onClick={() => setShowResidual((v) => !v)}
                >
                  <span>Technical Details: 20x Amplified Pixel Difference Map</span>
                  <IconChevron open={showResidual} />
                </button>
                {showResidual && (
                  <div className="disclosure-body">
                    <div className="photo-frame" style={{ maxWidth: 460 }}>
                      <img src={imgUrl("difference")} alt="20x Residual Map" />
                      <div className="photo-caption">Absolute Luminance Difference (20x Gain)</div>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </section>
        )}

        {/* JPEG Attack & Recovery */}
        {job && (
          <section className="stage-section">
            <div className="stage-header">
              <h3 className="stage-title">
                <span className="stage-number">3</span>
                <span>Extraction &amp; JPEG Compression Test</span>
              </h3>
            </div>

            <div className="stage-body">
              <div className="form-row">
                <div className="field">
                  <label className="field-label" htmlFor="ph-jpeg">Simulated JPEG Re-Compression</label>
                  <select id="ph-jpeg" value={quality} onChange={(e) => setQuality(e.target.value)}>
                    <option value="0">None (Lossless PNG)</option>
                    <option value="90">JPEG Quality 90</option>
                    <option value="75">JPEG Quality 75</option>
                    <option value="50">JPEG Quality 50</option>
                    <option value="30">JPEG Quality 30</option>
                  </select>
                </div>
                <div className="field">
                  <label className="field-label" htmlFor="ph-ext">Or Upload External Image</label>
                  <input
                    id="ph-ext"
                    type="file"
                    accept="image/*"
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
                    <span>{res.recovered ? "Secret Recovered & Verified" : "Extraction Failed"}</span>
                  </span>
                  <div className="recovered-box">
                    {res.recovered
                      ? res.secret
                      : "Unable to recover secret: wrong passphrase or JPEG quantization exceeded parity budget."}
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
