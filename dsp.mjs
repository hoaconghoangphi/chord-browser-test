// JS port of the feature extraction behind Crema: pumpp HCQTMag -> librosa.cqt
// (sr 44100, hop 4096, C1, 6 octaves x 36 bins, harmonics 1 and 2, dB re max).
// Harmonic 2 is harmonic 1 shifted up one octave, so one 7-octave CQT covers both.
export const SR = 44100, HOP = 4096;
const BPO = 36, OCTAVES = 7, FMIN = 32.70319566257483, BINS = 216;
const TOP_SR = SR / 2, NFFT = 1024; export { NFFT };

export function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1, step = n / len;
    for (let i = 0; i < n; i += len) for (let k = 0; k < half; k++) {
      const c = COS[k * step], s = SIN[k * step], a = i + k, b = a + half;
      const xr = re[b] * c - im[b] * s, xi = re[b] * s + im[b] * c;
      re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
    }
  }
}
const COS = Float64Array.from({ length: NFFT / 2 }, (_, k) => Math.cos(-2 * Math.PI * k / NFFT));
const SIN = Float64Array.from({ length: NFFT / 2 }, (_, k) => Math.sin(-2 * Math.PI * k / NFFT));

// Sparse FFT-domain wavelets for one octave; identical for every octave because
// sample rate and frequency halve together.
export function buildBasis(shift = 0) {
  const r = 2 ** (2 / BPO), alpha = (r - 1) / (r + 1), Q = 1 / alpha, rows = [];
  for (let b = 0; b < BPO; b++) {
    const f = FMIN * 2 ** (OCTAVES - 1 + (b + shift) / BPO), len = Q * TOP_SR / f;
    const start = Math.floor(-len / 2), n = Math.ceil(Math.floor(len / 2) - start);
    const re = new Float64Array(NFFT), im = new Float64Array(NFFT), pad = (NFFT - n) >> 1;
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const w = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / n), p = 2 * Math.PI * f / TOP_SR * (start + i);
      re[pad + i] = w * Math.cos(p); im[pad + i] = w * Math.sin(p); sum += w;
    }
    // L1 norm, then librosa's lengths/n_fft and 1/sqrt(length) scaling.
    const g = len / NFFT / sum / Math.sqrt(len);
    for (let i = 0; i < NFFT; i++) { re[i] *= g; im[i] *= g; }
    fft(re, im);
    const m = NFFT / 2 + 1, mag = Array.from({ length: m }, (_, i) => Math.hypot(re[i], im[i]));
    const sorted = [...mag].sort((x, y) => x - y), total = sorted.reduce((x, y) => x + y, 0);
    let c = 0, k = 0;
    while ((c += sorted[k] / total) < 0.01) k++;
    const idx = []; for (let i = 0; i < m; i++) if (mag[i] >= sorted[k]) idx.push(i);
    rows.push({ idx: Int32Array.from(idx), re: Float64Array.from(idx, (i) => re[i]), im: Float64Array.from(idx, (i) => im[i]), len });
  }
  return rows;
}

// Half-band windowed-sinc decimator. The bins read after each stage sit below
// 0.4 of the new Nyquist, so a short filter leaves them untouched.
const TAPS = 63;
const HALFBAND = (() => {
  const h = new Float64Array(TAPS), c = (TAPS - 1) / 2; let s = 0;
  for (let i = 0; i < TAPS; i++) {
    const x = i - c, t = 2 * Math.PI * (i + 1) / (TAPS + 1);
    h[i] = (x === 0 ? 0.5 : Math.sin(Math.PI * x / 2) / (Math.PI * x)) * (0.42 - 0.5 * Math.cos(t) + 0.08 * Math.cos(2 * t));
    s += h[i];
  }
  return h.map((v) => v / s * Math.SQRT2); // sqrt(2): librosa resample(scale=True)
})();
export function decimate(x) {
  const n = Math.ceil(x.length / 2), c = (TAPS - 1) / 2, y = new Float32Array(n);
  const pad = new Float32Array(x.length + 2 * c + 2); pad.set(x, c); // zero-padded edges
  const m = (c + 1) / 2, h = new Float64Array(m), mid = HALFBAND[c];
  for (let k = 0; k < m; k++) h[k] = HALFBAND[c + 2 * k + 1]; // even offsets from the centre are zero
  for (let i = 0; i < n; i++) {
    const o = 2 * i + c; let s = mid * pad[o];
    for (let k = 0, d = 1; k < m; k++, d += 2) s += h[k] * (pad[o - d] + pad[o + d]);
    y[i] = s;
  }
  return y;
}

export function hcqt(y) {
  const frames = Math.max(1, Math.floor(y.length / HOP)), basis = buildBasis();
  const all = new Float32Array(frames * BPO * OCTAVES), stride = BPO * OCTAVES;
  const re = new Float64Array(NFFT), im = new Float64Array(NFFT);
  let sig = decimate(y), hop = HOP / 2;
  for (let oct = OCTAVES - 1; oct >= 0; oct--) {

    // Two real frames per complex FFT: frame t in re, frame t+1 in im.
    for (let t = 0; t < frames; t += 2) {
      const o1 = t * hop - NFFT / 2, o2 = o1 + hop, len = sig.length, two = t + 1 < frames;
      for (let i = 0; i < NFFT; i++) {
        const p = o1 + i, q = o2 + i;
        re[i] = p >= 0 && p < len ? sig[p] : 0; im[i] = two && q >= 0 && q < len ? sig[q] : 0;
      }
      fft(re, im);
      for (let b = 0; b < BPO; b++) {
        const w = basis[b], idx = w.idx, wr = w.re, wi = w.im;
        let a1 = 0, c1 = 0, a2 = 0, c2 = 0;
        for (let k = 0; k < idx.length; k++) {
          const f = idx[k], g = (NFFT - f) & (NFFT - 1), x = wr[k], y = wi[k];
          const r1 = re[f] + re[g], i1 = im[f] - im[g], r2 = im[f] + im[g], i2 = re[g] - re[f];
          a1 += x * r1 - y * i1; c1 += x * i1 + y * r1; a2 += x * r2 - y * i2; c2 += x * i2 + y * r2;
        }
        const at = t * stride + oct * BPO + b;
        all[at] = Math.sqrt(a1 * a1 + c1 * c1) / 2;
        if (two) all[at + stride] = Math.sqrt(a2 * a2 + c2 * c2) / 2;
      }
    }
    if (oct) { sig = decimate(sig); hop /= 2; }
  }
  const out = new Float32Array(frames * BINS * 2);
  for (let h = 0; h < 2; h++) {
    let max = 1e-5;
    for (let t = 0; t < frames; t++) for (let b = 0; b < BINS; b++) max = Math.max(max, all[t * stride + b + h * BPO]);
    for (let t = 0; t < frames; t++) for (let b = 0; b < BINS; b++)
      out[(t * BINS + b) * 2 + h] = Math.max(-80, 20 * Math.log10(Math.max(1e-5, all[t * stride + b + h * BPO]) / max));
  }
  return { data: out, frames };
}

const PITCHES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const DEGREES = ["1", "b2", "2", "b3", "3", "4", "b5", "5", "b6", "6", "b7", "7"];
const TONES = {
  maj: [0, 4, 7], min: [0, 3, 7], dim: [0, 3, 6], aug: [0, 4, 8], maj6: [0, 4, 7, 9], min6: [0, 3, 7, 9],
  7: [0, 4, 7, 10], maj7: [0, 4, 7, 11], min7: [0, 3, 7, 10], minmaj7: [0, 3, 7, 11], dim7: [0, 3, 6, 9],
  hdim7: [0, 3, 6, 10], sus2: [0, 2, 7], sus4: [0, 5, 7],
};
// librosa.sequence.viterbi_discriminative with the uniform self-loop matrix stored
// in Crema's pump. Uniform off-diagonals reduce each step to "stay" or "jump from best".
const P_STAY = 0.957154635467057, TINY = 1.1754943508222875e-38;
function viterbi(tag, frames, n, best) {
  const stay = Math.log(P_STAY), jump = Math.log((1 - P_STAY) / (n - 1)), from = new Uint8Array(frames * n);
  let v = Float64Array.from({ length: n }, (_, i) => Math.log(tag[i] + TINY));
  for (let t = 1; t < frames; t++) {
    let m = 0; for (let i = 1; i < n; i++) if (v[i] > v[m]) m = i;
    const w = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const s = v[i] + stay, j = v[m] + jump, keep = s >= j;
      w[i] = (keep ? s : j) + Math.log(tag[t * n + i] + TINY);
      from[t * n + i] = keep ? i : m;
    }
    v = w;
  }
  best[frames - 1] = v.indexOf(Math.max(...v));
  for (let t = frames - 1; t > 0; t--) best[t - 1] = from[t * n + best[t]];
}
// Port of ChordTagTransformer.inverse (Viterbi) plus Crema's inversion rule.
export function decode(tag, bass, frames, labels) {
  const n = labels.length, best = new Int32Array(frames), out = [];
  viterbi(tag, frames, n, best);
  for (let s = 0; s < frames;) {
    let e = s + 1; while (e < frames && best[e] === best[s]) e++;
    let chord = labels[best[s]];
    if (chord !== "N" && chord !== "X") {
      const mean = new Float64Array(13);
      for (let t = s; t <= Math.min(e, frames - 1); t++) for (let i = 0; i < 13; i++) mean[i] += Math.log(bass[t * 13 + i]);
      const pc = mean.indexOf(Math.max(...mean)), [root, q] = chord.split(":");
      const rel = pc < 12 ? (pc - PITCHES.indexOf(root) + 12) % 12 : 0;
      if (rel && TONES[q].includes(rel)) chord += "/" + DEGREES[rel];
    }
    out.push({ time: Math.round(s * HOP / SR * 1000) / 1000, chord });
    s = e;
  }
  return out;
}
