// Worker in two roles. Child: runs the nets on chunks sent over a MessagePort. Coordinator: features and decoding.
// The page creates all workers and joins them with MessageChannels, because some browsers refuse nested workers.
import { analysePool } from "./mxl_run.mjs";
const base = "./ort/ort.wasm.min.mjs";
const ask = (p, msg, tr) => new Promise((ok, no) => { p.onmessage = (e) => e.data?.error ? no(Error(e.data.error)) : ok(e.data); p.postMessage(msg, tr ?? []); });
async function child(port, nets) {
  const ort = await import(base); ort.env.wasm.numThreads = 1; const sessions = [];
  for (const n of nets) sessions.push(await ort.InferenceSession.create(new Uint8Array(await (await fetch(`./mxl${n}.onnx`)).arrayBuffer())));
  return async ({ x, n }) => { const o = new Float32Array(n * 100); for (const s of sessions) { const d = (await s.run({ cqt: new ort.Tensor("float32", x, [1, n, 252]) })).probs.data; for (let i = 0; i < o.length; i++) o[i] += d[i] / sessions.length; } return o; };
}
onmessage = async ({ data: m }) => {
  if (m.child) { const ready = child(m.child, m.nets); m.child.onmessage = async (e) => { try { const f = await ready; if (e.data === "ping") return m.child.postMessage("ready"); const o = await f(e.data); m.child.postMessage(o, [o.buffer]); } catch (x) { m.child.postMessage({ error: String(x) }); } }; return; }
  try {
    const t0 = performance.now(), dict = await (await fetch("./mxl.json")).json(); await Promise.all(m.ports.map((p) => ask(p, "ping"))); const load = performance.now() - t0;
    postMessage({ ...(await analysePool(m.pcm, m.ports.map((p) => (x, n) => ask(p, { x, n }, [x.buffer])), dict)), load });
  } catch (e) { postMessage({ error: String(e?.stack ?? e) }); }
};
