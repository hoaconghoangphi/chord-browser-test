import { melSpectrogram, runChunks } from "./beats.mjs"; import { decode } from "./decode.mjs";
const start = (net, gpu) => new Promise((ok, no) => {
  const w = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" }); let res, rej; w.onerror = (e) => (rej ?? no)(new Error(e.message || "worker failed"));
  w.onmessage = ({ data }) => (data.error ? (rej ?? no)(new Error(data.error)) : data.ok ? ok(run) : res(data.r)); const run = (c) => new Promise((a, b) => { res = a; rej = b; w.postMessage(c, [c.buffer]); }); run.stop = () => w.terminate(); w.postMessage({ net, gpu });
});
/** file: ArrayBuffer of an audio file. -> grid and timings in seconds */
export async function analyse(file, { net = "beats.onnx", workers = 2, gpu = false, assets = "./out/" } = {}) {
  const T = [performance.now()], lap = () => { T.push(performance.now()); return +((T.at(-1) - T.at(-2)) / 1000).toFixed(2); }, time = {};
  const a = await new OfflineAudioContext(1, 1, 22050).decodeAudioData(file), x = new Float32Array(a.length); for (let c = 0; c < a.numberOfChannels; c++) { const d = a.getChannelData(c); for (let i = 0; i < x.length; i++) x[i] += d[i] / a.numberOfChannels; } time.decode = lap();
  const mel = melSpectrogram(x, await (await fetch(new URL(assets + "mel.json", import.meta.url))).json()); time.mel = lap();
  const nets = await Promise.all(Array.from({ length: workers }, () => start(new URL(assets + net, import.meta.url).href, gpu))); time.load = lap();
  let l; try { l = await runChunks(mel, nets); } finally { nets.forEach((n) => n.stop()); } time.net = lap();
  const g = decode(l.beat, l.downbeat); time.grid = lap(); time.total = +((T.at(-1) - T[0]) / 1000).toFixed(2); return { ...g, seconds: a.duration, time, logits: l };
}
