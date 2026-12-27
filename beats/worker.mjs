// One net per worker. First message {net, gpu}; then Float32Array chunks -> logits
let s, ort;
onmessage = async ({ data: m }) => {
  try {
    if (m.net) {
      ort = await import(m.gpu ? "./ort/ort.webgpu.min.mjs" : "./ort/ort.wasm.min.mjs"); ort.env.wasm.numThreads = 1;
      s = await ort.InferenceSession.create(new Uint8Array(await (await fetch(m.net)).arrayBuffer()), { executionProviders: [m.gpu ? "webgpu" : "wasm"] }); return postMessage({ ok: 1 });
    }
    const r = (await s.run({ spect: new ort.Tensor("float32", m, [1, 1500, 128]) })).logits.data; postMessage({ r }, [r.buffer]);
  } catch (e) { postMessage({ error: String(e?.message ?? e) }); }
};
