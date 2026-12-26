// JS port of the audio features and decoder behind Music X Lab's chord nets:
// librosa.hybrid_cqt (sr 22050, hop 512, 36 bins per octave), bins C1..B7 only (all the net reads), and its HMM.
import { fft, buildBasis, decimate, NFFT } from "./dsp.mjs";
export const RATE = 22050, STEP = 512, BINS = 252;
const BPO = 36, OCT = 7, HALF = NFFT / 2;
// librosa.estimate_tuning with 36 bins per octave: histogram peak of parabolic-interpolated STFT peaks, 0.01 bin wide.
export function tuning(y, every = 1) {
  const N = 2048, W = Float64Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N)), M = N / 2 + 1;
  const lo = Math.ceil(150 * N / RATE), hi = Math.ceil(4000 * N / RATE) - 1, frames = 1 + Math.floor(y.length / STEP), P = [], A = [], re = new Float64Array(N), im = new Float64Array(N), s = new Float64Array(M);
  for (let t = 0; t < frames; t += every) {
    const o = t * STEP - N / 2; for (let i = 0; i < N; i++) { const p = o + i; re[i] = p >= 0 && p < y.length ? y[p] * W[i] : 0; im[i] = 0; }
    fft2(re, im); let max = 0; for (let k = 0; k < M; k++) max = Math.max(max, s[k] = Math.hypot(re[k], im[k]));
    const ref = 0.1 * max;
    for (let k = lo; k <= hi; k++) if (s[k] > ref && s[k] > s[k - 1] && s[k] >= s[k + 1]) { // librosa localmax on S*(S>ref)
      const a = (s[k + 1] - s[k - 1]) / 2, b = 2 * s[k] - s[k + 1] - s[k - 1], d = Math.abs(b) < 1e-30 ? 0 : a / b; P.push((k + d) * RATE / N); A.push(s[k] + 0.5 * a * d); }
  }
  const med = Float64Array.from(A).sort(), q = med.length, th = q ? (med[(q - 1) >> 1] + med[q >> 1]) / 2 : 0, h = new Float64Array(100);
  P.forEach((f, i) => { if (A[i] < th) return; let r = BPO * Math.log2(f / 27.5); r -= Math.floor(r); if (r >= 0.5) r -= 1; h[Math.min(99, Math.floor((r + 0.5) * 100))]++; });
  return q ? h.indexOf(Math.max(...h)) / 100 - 0.5 : 0;
}
// 2048-point real FFT through the 1024-point one: split into even and odd samples.
const er = new Float64Array(NFFT), ei = new Float64Array(NFFT);
function fft2(re, im) {
  for (let i = 0; i < NFFT; i++) { er[i] = re[2 * i]; ei[i] = re[2 * i + 1]; } fft(er, ei);
  for (let k = 0; k <= NFFT; k++) { const f = k & (NFFT - 1), g = (NFFT - k) & (NFFT - 1), xr = (er[f] + er[g]) / 2, xi = (ei[f] - ei[g]) / 2, yr = (ei[f] + ei[g]) / 2, yi = (er[g] - er[f]) / 2, c = Math.cos(Math.PI * k / NFFT), s = -Math.sin(Math.PI * k / NFFT);
    re[k] = xr + yr * c - yi * s; im[k] = xi + yr * s + yi * c; }
}
export function features(y, tune) {
  const frames = 1 + Math.floor(y.length / STEP), basis = buildBasis(tune), out = new Float32Array(frames * BINS), re = new Float64Array(NFFT), im = new Float64Array(NFFT);
  // Short filters (top of the range) use magnitudes only: |basis| . |hann STFT|.
  const pseudo = basis.map((w) => w.len <= NFFT / 2 ? Float64Array.from(w.re, (r, i) => Math.hypot(r, w.im[i]) * Math.sqrt(w.len / NFFT)) : null), m1 = new Float64Array(HALF + 1), m2 = new Float64Array(HALF + 1);
  let sig = y, hop = STEP;
  for (let oct = OCT - 1; oct >= 0; oct--) {
    for (let t = 0; t < frames; t += 2) {
      const o = t * hop - HALF, len = sig.length, two = t + 1 < frames;
      for (let i = 0; i < NFFT; i++) { const p = o + i, q = p + hop; re[i] = p >= 0 && p < len ? sig[p] : 0; im[i] = two && q >= 0 && q < len ? sig[q] : 0; }
      fft(re, im);
      if (oct === OCT - 1) for (let k = 0; k <= HALF; k++) { // Hann window applied in the frequency domain, then the two frames separated
        const W = (f) => { f &= NFFT - 1; const a = (f - 1) & (NFFT - 1), b = (f + 1) & (NFFT - 1); return [re[f] / 2 - (re[a] + re[b]) / 4, im[f] / 2 - (im[a] + im[b]) / 4]; };
        const [fr, fi] = W(k), [gr, gi] = W(NFFT - k); m1[k] = Math.hypot(fr + gr, fi - gi) / 2; m2[k] = Math.hypot(fi + gi, gr - fr) / 2; }
      for (let b = 0; b < BPO; b++) {
        const { idx, re: wr, im: wi } = basis[b], at = t * BINS + oct * BPO + b;
        if (oct === OCT - 1 && pseudo[b]) { const w = pseudo[b]; let a = 0, c = 0; for (let k = 0; k < idx.length; k++) if (idx[k] <= HALF) { a += w[k] * m1[idx[k]]; c += w[k] * m2[idx[k]]; } out[at] = a; if (two) out[at + BINS] = c; continue; }
        let a1 = 0, c1 = 0, a2 = 0, c2 = 0;
        for (let k = 0; k < idx.length; k++) { const f = idx[k], g = (NFFT - f) & (NFFT - 1), x = wr[k], z = wi[k], r1 = re[f] + re[g], i1 = im[f] - im[g], r2 = im[f] + im[g], i2 = re[g] - re[f];
          a1 += x * r1 - z * i1; c1 += x * i1 + z * r1; a2 += x * r2 - z * i2; c2 += x * i2 + z * r2; }
        out[at] = Math.sqrt(a1 * a1 + c1 * c1) / 2; if (two) out[at + BINS] = Math.sqrt(a2 * a2 + c2 * c2) / 2;
      }
    }
    if (oct) { sig = decimate(sig); hop /= 2; }
  }
  return { data: out, frames };
}
// 44.1 kHz mono -> 22.05 kHz. decimate() carries librosa's sqrt(2) gain; the net ignores level, but keep it exact.
export function half(y) { const x = decimate(y); for (let i = 0; i < x.length; i++) x[i] *= Math.SQRT1_2; return x; }
// probs: [frames, 100] = triad 73, bass 13, 7th 4, 9th 4, 11th 3, 13th 3. Leaving a chord costs 30 nats.
const AT = [0, 73, 86, 90, 94, 97], LEAVE = 30;
export function decode(probs, frames, { names, parts }) {
  const n = names.length, use = parts.map((p) => p.map((v, i) => i === 1 ? AT[1] + v + 1 : v < 0 ? -1 : AT[i] + v)), stay = new Uint8Array(frames * n), top = new Uint16Array(frames), lg = new Float64Array(100);
  let v = new Float64Array(n).fill(-Infinity); v[0] = 0;
  for (let t = 0; t < frames; t++) {
    for (let i = 0; i < 100; i++) lg[i] = Math.log(probs[t * 100 + i]);
    const jump = t ? v[top[t - 1]] - LEAVE : -Infinity; let best = -Infinity;
    for (let c = 0; c < n; c++) { const u = use[c]; let s = 0; for (let k = 0; k < 6; k++) if (u[k] >= 0) s += lg[u[k]]; const keep = v[c] > jump; if (keep) stay[t * n + c] = 1; v[c] = (keep || !t ? v[c] : jump) + s; if (v[c] > best) { best = v[c]; top[t] = c; } }
  }
  const path = new Uint16Array(frames); path[frames - 1] = top[frames - 1];
  for (let t = frames - 1; t > 0; t--) path[t - 1] = stay[t * n + path[t]] ? path[t] : top[t - 1];
  const out = []; for (let t = 0; t < frames; t++) if (!t || path[t] !== path[t - 1]) out.push({ time: Math.round(t * STEP / RATE * 1000) / 1000, chord: names[path[t]] });
  return out;
}
