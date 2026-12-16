export default function SecurityInsights() {
  return (
    <div>
      <div className="page-intro">
        <h2 className="page-title">System Methodology &amp; Mathematical Formulation</h2>
        <p className="page-lead">
          Cryptographic protection, transform-domain embedding, portfolio allocation mathematics, and known limitations.
        </p>
      </div>

      <section className="stage-section">
        <div className="stage-header">
          <h3 className="stage-title">Cryptographic Framing, Optimization &amp; Empirical Boundaries</h3>
        </div>
        <div className="stage-body">
        <div className="doc-section">
          <h3 className="doc-heading">1. AES-256-GCM Authenticated Encryption &amp; Framing</h3>
          <p className="doc-text">
            Before any carrier selection occurs, plaintext secrets are encrypted using AES-256-GCM with a key derived via
            PBKDF2-HMAC-SHA256 from the user passphrase, a fresh 96-bit nonce, and a 128-bit authentication tag. Any modification
            or decryption with an incorrect passphrase causes tag verification to fail cleanly rather than returning corrupted text.
          </p>
          <div className="equation-block">
            Frame (B bytes) = Nonce (12 B) || Ciphertext (|secret| B) || GCM Tag (16 B)
          </div>
        </div>

        <div className="doc-section">
          <h3 className="doc-heading">2. Image, Audio &amp; Video Embedding</h3>
          <p className="doc-text">
            Each allocated fragment is wrapped with CRC32 integrity verification and Reed-Solomon forward error correction
            before transform-domain Quantization Index Modulation (QIM):
          </p>
          <p className="doc-text">
            <b>Audio (STFT-QIM):</b> Log-magnitude FFT bins between 1&ndash;4 kHz are quantized onto key-permuted even/odd
            lattices (<code>N_FFT=512</code>, step &Delta; = 0.8) with bit repetition.
            <br />
            <b>Video &amp; Still Image (DCT-QIM):</b> Low-frequency AC coefficients of 8&times;8 luma DCT blocks are modulated along key-seeded
            positions. In Motion-Aware mode, selection is restricted to the top 30% highest inter-frame motion blocks. In Photo mode,
            key-seeded pseudorandom dither shifts in [-&Delta;, +&Delta;) suppress periodic comb artifacts in coefficient histograms.
          </p>
        </div>

        <div className="doc-section">
          <h3 className="doc-heading">3. Fixed vs. Adaptive Allocation</h3>
          <p className="doc-text">
            <b>Fixed Baseline:</b> Divides encrypted bytes equally (1/3 each) across Image, Audio, and Video carriers, clamping
            saturated carriers to net capacity C_i and redistributing overflow via water-filling.
            <br />
            <b>Adaptive Heuristic:</b> Assigns suitability weights combining measured signal complexity (CS_i &isin; [0.05, 1.0]
            from Laplacian variance, Sobel edge density, RMS dynamism, and inter-frame motion variance) with diminishing-returns
            capacity scaling:
          </p>
          <div className="equation-block">
            W_i = alpha_i * CS_i * log2(1 + C_i)
          </div>
        </div>

        <div className="doc-section">
          <h3 className="doc-heading">4. Risk-Portfolio Optimization (Markowitz SLSQP)</h3>
          <p className="doc-text">
            Adapts convex Mean-Variance Portfolio Theory to distribute fraction vector x = b / B across modalities using
            Sequential Least Squares Programming (SLSQP):
          </p>
          <div className="equation-block">
            minimize  (1 - lambda) * (x^T Sigma x / Tr(Sigma))  +  lambda * 0.5 * ||x - w_cap||_2^2
            {"\n"}subject to  sum(x_i) = 1,   0 &lt;= x_i &lt;= C_i / B,   lambda in [0.0, 1.0]
          </div>
          <p className="doc-text">
            At <code>lambda = 0.00</code>, the solver minimizes modeled variance proxy b^T &Sigma; b. At <code>lambda = 1.00</code>, it aligns
            strictly with proportional carrier capacity shares w_cap = C_i / &Sigma;C. Continuous outputs are rounded to integer bytes
            via Largest Remainder (Hamilton) apportionment guaranteeing <code>sum(b_i) == B</code> with zero capacity overflow.
          </p>
        </div>

        <div className="doc-section">
          <h3 className="doc-heading">5. Covariance Matrix &amp; Regularization</h3>
          <p className="doc-text">
            The baseline diagonal covariance matrix assigns per-carrier penalty variance inversely proportional to squared signal
            complexity: <code>Sigma = diag(1 / CS_I^2, 1 / CS_A^2, 1 / CS_V^2)</code>. Custom matrices are symmetrized and
            regularized via spectral eigenvalue flooring (<code>max(lambda_i, epsilon)</code>) to guarantee strict positive-definiteness
            for the QP solver.
          </p>
        </div>

        <div className="doc-section">
          <h3 className="doc-heading">6. Extraction, Recovery &amp; Known Limitations</h3>
          <p className="doc-text">
            During extraction, each carrier decodes its embedded bits blindly using shared keys, repairs random bit errors via inner
            Reed-Solomon parity, reassembles the encrypted frame, and authenticates the AES-GCM tag.
          </p>
          <div className="notice warning" style={{ marginTop: 8 }}>
            <span>
              <b>Measured vs. Modeled Metrics:</b> PSNR, SNR, and SSIM are measured directly between cover and stego signals.
              By contrast, modeled variance (<code>b^T Sigma b</code>) and Relative Risk Index are internal optimization proxies derived from
              signal complexity heuristics&mdash;they do not constitute empirical proof of undetectability against trained deep-learning
              steganalysis detectors.
            </span>
          </div>
        </div>
        </div>
      </section>
    </div>
  );
}
