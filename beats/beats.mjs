// Beat This! front end and chunking in JS. samples: 22.05 kHz mono. runNet(Float32Array chunk*128) -> Float32Array 2*chunk
export const MELS = 128, HOP = 441, N = 1024;
const COS = Float64Array.from({ length: N / 2 }, (_, k) => Math.cos((2 * Math.PI * k) / N)), SIN = Float64Array.from({ length: N / 2 }, (_, k) => -Math.sin((2 * Math.PI * k) / N));
const WIN = Float64Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N)), REV = Uint16Array.from({ length: N }, (_, i) => { let r = 0; for (let b = 1, k = N >> 1; k; b <<= 1, k >>= 1) if (i & b) r |= k; return r; });
function fft(re, im) {
  for (let i = 0; i < N; i++) { const j = REV[i]; if (j > i) { let x = re[i]; re[i] = re[j]; re[j] = x; x = im[i]; im[i] = im[j]; im[j] = x; } }
  for (let size = 2; size <= N; size <<= 1) for (let half = size >> 1, step = N / size, i = 0; i < N; i += size) for (let k = 0; k < half; k++) {
    const c = COS[k * step], s = SIN[k * step], a = i + k, b = a + half, x = re[b] * c - im[b] * s, y = re[b] * s + im[b] * c; re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y;
  }
}
/** Log mel spectrogram, frames x 128. Two real frames share one complex FFT. mel: [first bin, weights] per band. */
export function melSpectrogram(x, mel) {
  const L = x.length, T = 1 + Math.floor(L / HOP), out = new Float32Array(T * MELS), re = new Float64Array(N), im = new Float64Array(N), A = new Float64Array(N / 2 + 1), B = new Float64Array(N / 2 + 1);
  const at = (i) => x[i < 0 ? -i : i >= L ? 2 * L - 2 - i : i] ?? 0;
  const bands = (m, t) => { for (let b = 0; b < MELS; b++) { const [k0, w] = mel[b]; let s = 0; for (let k = 0; k < w.length; k++) s += w[k] * m[k0 + k]; out[t * MELS + b] = Math.log1p((1000 / 32) * s); } };
  for (let t = 0; t < T; t += 2) {
    const s = t * HOP - N / 2; for (let i = 0; i < N; i++) { re[i] = at(s + i) * WIN[i]; im[i] = t + 1 < T ? at(s + HOP + i) * WIN[i] : 0; }
    fft(re, im);
    for (let k = 0; k <= N / 2; k++) { const j = (N - k) % N, a = re[k] + re[j], b = im[k] - im[j], c = im[k] + im[j], d = re[j] - re[k]; A[k] = Math.sqrt(a * a + b * b) / 2; B[k] = Math.sqrt(c * c + d * d) / 2; }
    bands(A, t); if (t + 1 < T) bands(B, t + 1);
  }
  return { data: out, frames: T };
}
/** nets: one runNet per worker; chunks are shared between them. Same chunk rule as the authors' split_piece (keep_first). */
export async function runChunks({ data, frames }, nets, CHUNK = 1500, BORDER = 6) {
  const starts = []; for (let s = -BORDER; s < frames - BORDER; s += CHUNK - 2 * BORDER) starts.push(s);
  if (frames > CHUNK - 2 * BORDER) starts[starts.length - 1] = frames - (CHUNK - BORDER);
  const parts = [], todo = starts.map((s, i) => i);
  await Promise.all(nets.map(async (run) => { while (todo.length) { const i = todo.shift(), c = new Float32Array(CHUNK * MELS), a = Math.max(0, starts[i]), z = Math.min(frames, starts[i] + CHUNK); c.set(data.subarray(a * MELS, z * MELS), (a - starts[i]) * MELS); parts[i] = await run(c); } }));
  const beat = new Float32Array(frames).fill(-1000), downbeat = new Float32Array(frames).fill(-1000);
  for (let i = starts.length - 1; i >= 0; i--) for (let k = BORDER; k < CHUNK - BORDER; k++) { const t = starts[i] + k; if (t >= 0 && t < frames) { beat[t] = parts[i][k]; downbeat[t] = parts[i][CHUNK + k]; } }
  return { beat, downbeat };
}
