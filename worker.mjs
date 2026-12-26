import * as ort from "./ort/ort.wasm.min.mjs";
import { hcqt, decode } from "./dsp.mjs";
import { benchCqt, benchLoops } from "./bench.mjs";
ort.env.wasm.numThreads = 1; // threads need COOP/COEP headers; keep the test on the conservative path
let session, labels;
onmessage = async ({ data: pcm }) => {
  try {
    const t0 = performance.now();
    if (!session) {
      labels = (await (await fetch("./meta.json")).json()).labels;
      session = await ort.InferenceSession.create(new Uint8Array(await (await fetch("./chord.onnx")).arrayBuffer()));
    }
    if (pcm === "bench") {
      const cqt = benchCqt(), nn = [], x = new Float32Array(107 * 432).fill(-40);
      for (let i = 0; i < 5; i++) { const t = performance.now(); await session.run({ cqt: new ort.Tensor("float32", x, [1, 107, 216, 2]) }); nn.push(Math.round(performance.now() - t)); }
      return postMessage({ workerLoops: benchLoops(), workerCqt: cqt, workerNn: nn });
    }
    const t1 = performance.now(), { data, frames } = hcqt(pcm), t2 = performance.now();
    const o = await session.run({ cqt: new ort.Tensor("float32", data, [1, frames, 216, 2]) });
    const timeline = decode(o.chord_tag.data, o.chord_bass.data, frames, labels), t3 = performance.now();
    postMessage({ timeline, load: t1 - t0, cqt: t2 - t1, nn: t3 - t2 });
  } catch (e) { postMessage({ error: String(e) }); }
};
