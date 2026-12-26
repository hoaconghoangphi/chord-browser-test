// Whole Music X Lab path on 22.05 kHz mono samples; ort and the sessions come from the caller (browser or node).
import { tuning, features, decode, BINS } from "./mxl.mjs";
const CORE = 1120, CTX = 86; // 26 s kept per chunk, 2 s of context on each side: bounds memory on phones
export async function analyse(ort, y, sessions, dict, chunk = true) {
  const now = () => performance.now(), t0 = now(), tune = tuning(y), { data, frames } = features(y, tune), t1 = now(), probs = new Float32Array(frames * 100), step = chunk ? CORE : frames;
  for (let s = 0; s < frames; s += step) {
    const a = chunk ? Math.max(0, s - CTX) : 0, b = chunk ? Math.min(frames, s + CORE + CTX) : frames, e = Math.min(frames, s + step), x = new ort.Tensor("float32", data.subarray(a * BINS, b * BINS), [1, b - a, BINS]);
    for (const n of sessions) { const o = (await n.run({ cqt: x })).probs, d = await o.getData(); for (let i = s * 100, j = (s - a) * 100; i < e * 100; i++, j++) probs[i] += d[j] / sessions.length; o.dispose?.(); }
  }
  const t2 = now(), timeline = decode(probs, frames, dict);
  return { timeline, tune, tFeat: t1 - t0, tNet: t2 - t1, tDec: now() - t2 };
}
// The same path spread over several plain workers (no shared memory, so no COOP/COEP headers needed).
export async function analysePool(y, pool, dict) {
  const now = () => performance.now(), t0 = now(), tune = tuning(y), { data, frames } = features(y, tune), t1 = now(), probs = new Float32Array(frames * 100), jobs = [];
  for (let s = 0; s < frames; s += CORE) jobs.push(s);
  await Promise.all(pool.map(async (call) => { for (let s; (s = jobs.shift()) !== undefined;) { const a = Math.max(0, s - CTX), b = Math.min(frames, s + CORE + CTX), d = await call(data.slice(a * BINS, b * BINS), b - a); probs.set(d.subarray((s - a) * 100, (Math.min(frames, s + CORE) - a) * 100), s * 100); } }));
  const t2 = now(), timeline = decode(probs, frames, dict); return { timeline, tune, tFeat: t1 - t0, tNet: t2 - t1, tDec: now() - t2 };
}
