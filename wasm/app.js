// zstt WASM 最小加载与麦克风测试页（见 index.html）。
// 导出约定与 include/zstt.h 一致：zstt_alloc/zstt_free/zstt_engine_create_from_memory/
// zstt_transcribe_pcm/zstt_free_text/zstt_version + memory。
const WASM_URL = "zstt.wasm"; // 与页面同目录；部署时替换为实际路径
const MODEL_URLS = {
  config: "config.json",
  weights: "model.safetensors",
  tokenizer: "tokenizer.json",
};

let api = null;
let engine = 0;

async function init() {
  const bytes = await (await fetch(WASM_URL)).arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes, { env: {} });
  api = instance.exports;
  setStatus("WASM 已加载，version=" + readCString(api.zstt_version()));
  // 预取模型三件套（部署时把文件放在同目录；缺失则只做静音冒烟）
  try {
    const [cfg, w, tok] = await Promise.all([
      fetch(MODEL_URLS.config).then((r) => r.arrayBuffer()),
      fetch(MODEL_URLS.weights).then((r) => r.arrayBuffer()),
      fetch(MODEL_URLS.tokenizer).then((r) => r.arrayBuffer()),
    ]);
    const c = copyToWasm(new Uint8Array(cfg));
    const wt = copyToWasm(new Uint8Array(w));
    const tk = copyToWasm(new Uint8Array(tok));
    const outPtr = api.zstt_alloc(4);
    const rc = api.zstt_engine_create_from_memory(
      c.ptr, cfg.byteLength, wt.ptr, w.byteLength, tk.ptr, tok.byteLength, outPtr);
    if (rc !== 0) throw new Error("create_from_memory rc=" + rc);
    engine = new DataView(api.memory.buffer).getUint32(outPtr, true);
    setStatus("模型已加载，可转写");
  } catch (e) {
    setStatus("未加载真实模型（" + e.message + "）；仅静音冒烟可用错误路径");
  }
}

function copyToWasm(src) {
  const ptr = api.zstt_alloc(Math.max(src.byteLength, 1));
  new Uint8Array(api.memory.buffer, ptr, src.byteLength).set(src);
  return { ptr };
}

function readCString(ptr) {
  const mem = new Uint8Array(api.memory.buffer);
  let end = ptr;
  while (mem[end] !== 0) end++;
  return new TextDecoder().decode(mem.subarray(ptr, end));
}

function transcribe(samplesF32) {
  if (!engine) throw new Error("engine 未初始化");
  const n = samplesF32.byteLength;
  const ptr = api.zstt_alloc(n);
  new Float32Array(api.memory.buffer, ptr, samplesF32.length).set(samplesF32);
  const outPtr = api.zstt_alloc(4);
  const rc = api.zstt_transcribe_pcm(engine, ptr, samplesF32.length, 16000, outPtr);
  api.zstt_free(ptr, n);
  if (rc !== 0) throw new Error("transcribe rc=" + rc);
  const textPtr = new DataView(api.memory.buffer).getUint32(outPtr, true);
  const text = readCString(textPtr);
  api.zstt_free_text(textPtr);
  return text;
}

async function record3s() {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const ctx = new AudioContext({ sampleRate: 16000 });
  const src = ctx.createMediaStreamSource(stream);
  const rec = new MediaRecorder(stream);
  const chunks = [];
  rec.ondataavailable = (e) => chunks.push(e.data);
  rec.start();
  await new Promise((r) => setTimeout(r, 3000));
  rec.stop();
  src.disconnect();
  stream.getTracks().forEach((t) => t.stop());
  const blob = await new Promise((r) => (rec.onstop = () => r(new Blob(chunks))));
  const buf = await blob.arrayBuffer();
  const audio = await ctx.decodeAudioData(buf.slice(0));
  const ch0 = audio.getChannelData(0);
  // decodeAudioData 已重采样到 context 采样率（16k）；多声道时混单声道。
  const mono = new Float32Array(ch0.length);
  mono.set(ch0);
  if (audio.numberOfChannels > 1) {
    for (let c = 1; c < audio.numberOfChannels; c++) {
      const d = audio.getChannelData(c);
      for (let i = 0; i < mono.length; i++) mono[i] += d[i];
    }
    const inv = 1 / audio.numberOfChannels;
    for (let i = 0; i < mono.length; i++) mono[i] *= inv;
  }
  await ctx.close();
  return mono;
}

function setStatus(s) { document.getElementById("status").textContent = s; }
function setOut(s) { document.getElementById("out").value = s; }

document.getElementById("demo").addEventListener("click", async () => {
  try {
    await init();
    const silence = new Float32Array(16000);
    setOut(engine ? transcribe(silence) : "(无模型：仅验证 WASM 加载与版本导出)");
  } catch (e) { setOut("错误: " + e.message); }
});
document.getElementById("mic").addEventListener("click", async () => {
  try {
    if (!api) await init();
    setStatus("录音中（3 秒）…");
    const pcm = await record3s();
    setOut(transcribe(pcm));
    setStatus("完成");
  } catch (e) { setOut("错误: " + e.message); }
});
