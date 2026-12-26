// Repeats the same 10 s of noise so warm-up, throttling and a missing JIT look different:
// warm-up = later rounds much faster; throttling = later rounds slower; no JIT = flat and slow.
import { hcqt } from "./dsp.mjs";
export function benchCqt(rounds = 5) {
  const y = new Float32Array(441000); let s = 1;
  for (let i = 0; i < y.length; i++) { s = (s * 16807) % 2147483647; y[i] = s / 1073741824 - 1; }
  return Array.from({ length: rounds }, () => { const t = performance.now(); hcqt(y); return Math.round(performance.now() - t); });
}

// The same integer loop in JS and in WebAssembly. With a JIT both take tens of ms.
const LOOP = new Uint8Array([0,97,115,109,1,0,0,0, 1,6,1,96,1,127,1,127, 3,2,1,0, 7,5,1,1,102,0,0, 10,30,1,28,1,1,127,
  3,64,32,1,65,31,108,65,7,106,33,1,32,0,65,1,107,34,0,13,0,11,32,1,11]);
export function benchLoops(n = 3e7) {
  const f = new WebAssembly.Instance(new WebAssembly.Module(LOOP)).exports.f, js = [], wasm = [];
  for (let r = 0; r < 3; r++) {
    let t = performance.now(), x = 0; for (let i = 0; i < n; i++) x = (Math.imul(x, 31) + 7) | 0; js.push(Math.round(performance.now() - t));
    t = performance.now(); if (f(n) !== x) throw new Error("loop mismatch"); wasm.push(Math.round(performance.now() - t));
  }
  return { js, wasm };
}
// iOS caps requestAnimationFrame at about 30 per second in Low Power Mode.
export const benchFps = () => new Promise((ok) => {
  let n = 0, t0; const tick = (t) => { t0 ??= t; if (t - t0 >= 1500) ok(Math.round(n / (t - t0) * 1000)); else { n++; requestAnimationFrame(tick); } };
  requestAnimationFrame(tick); setTimeout(() => ok(null), 4000);
});
