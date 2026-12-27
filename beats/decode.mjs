// Turns Beat This! logits into a regular grid of bars. Viterbi over whole beats, after the bar-pointer model of madmom's
// DBNDownBeatTrackingProcessor, plus: a 2-beat bar may interrupt 4/4 (at a cost).
export const FPS = 50;
const SHORT_BAR = 12, LAMBDA = 100, REGION = 16; // SHORT_BAR in nats
/** beat, downbeat: logits per frame. meter: beats per bar. -> {score, beats: [{time, pos}]}, pos 0 = first beat of a bar */
export function decodeMeter(beat, downbeat, meter, { minBpm = 55, maxBpm = 215, shortBar = SHORT_BAR } = {}) {
  const T = beat.length, lo = Math.ceil((60 * FPS) / maxBpm), hi = Math.floor((60 * FPS) / minBpm), N = hi - lo + 1, eps = 1e-5;
  const sum = [0, 1, 2].map(() => new Float64Array(T + 1)); // cumulative log scores: other beat, downbeat, no beat
  for (let t = 0; t < T; t++) {
    const p = (x) => (1 / (1 + Math.exp(-x))) * (1 - eps) + eps / 2, d = p(downbeat[t]), b = Math.max(p(beat[t]) - d, eps / 2);
    sum[0][t + 1] = sum[0][t] + Math.log(b); sum[1][t + 1] = sum[1][t] + Math.log(d); sum[2][t + 1] = sum[2][t] + Math.log(Math.max(1 - b - d, eps) / (REGION - 1));
  }
  const change = Array.from({ length: N }, (_, a) => { const w = Array.from({ length: N }, (_, b) => -LAMBDA * Math.abs((lo + b) / (lo + a) - 1)), z = Math.log(w.reduce((s, x) => s + Math.exp(x), 0)); return w.map((x) => x - z); });
  // end[t][pos][tau]: best score of a beat of length tau at position pos that ends at frame t
  const S = meter * N, end = new Float64Array((T + 1) * S).fill(-Infinity), from = new Int16Array((T + 1) * S).fill(-1);
  const beatScore = (t, n, pos) => { const r = Math.min(T, t + Math.max(1, Math.round(n / REGION))), z = Math.min(T, t + n), k = pos ? 0 : 1; return sum[k][r] - sum[k][t] + sum[2][z] - sum[2][Math.min(r, z)]; };
  let best = -Infinity, bestAt = -1;
  for (let t = 0; t < T; t++) for (let pos = 0; pos < meter; pos++) {
    const prev = [[(pos + meter - 1) % meter, 0]]; if (meter === 4 && pos === 0) prev.push([1, -shortBar]);
    for (let j = 0; j < N; j++) {
      const n = lo + j; let v = t < n ? sum[2][t] - Math.log(S) : -Infinity, src = -1; // the first beat may start anywhere in the first interval
      for (const [q, cost] of prev) for (let i = Math.max(0, j - 14); i < Math.min(N, j + 15); i++) { const x = end[t * S + q * N + i] + change[i][j] + cost; if (x > v) { v = x; src = q * N + i; } }
      if (v === -Infinity) continue;
      v += beatScore(t, n, pos); const z = Math.min(T, t + n), k = z * S + pos * N + j;
      if (t + n >= T) { if (v > best) { best = v; bestAt = [t, pos, j, src]; } } else { end[k] = v; from[k] = src; }
    }
  }
  const beats = []; let [t, pos, , src] = bestAt;
  for (;;) { beats.push({ time: t / FPS, pos }); if (src < 0) break; const i = src % N; pos = (src - i) / N; const k = t * S + src; t -= lo + i; src = from[k]; }
  beats.reverse();
  for (const b of beats) b.time = refine(beat, Math.round(b.time * FPS)) / FPS;
  return { score: best, meter, beats };
}
// Puts a beat on the net's own peak when one is within 60 ms, between frames.
function refine(x, t) {
  let m = t; for (let i = Math.max(1, t - 3); i <= Math.min(x.length - 2, t + 3); i++) if (x[i] > x[m]) m = i;
  if (x[m] < 0 || m < 1 || m > x.length - 2) return t;
  const c = x[m - 1] - 2 * x[m] + x[m + 1]; return c < 0 ? m + Math.max(-0.5, Math.min(0.5, (0.5 * (x[m - 1] - x[m + 1])) / c)) : m;
}
export function decode(beat, downbeat, o) { const r = [4, 3].map((m) => decodeMeter(beat, downbeat, m, o)); return { ...(r[0].score >= r[1].score ? r[0] : r[1]), lead: r[0].score - r[1].score }; }
