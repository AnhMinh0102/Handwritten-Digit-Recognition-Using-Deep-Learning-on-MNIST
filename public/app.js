/* Ứng dụng web nhận diện chữ số MNIST bằng ONNX Runtime Web (chạy client-side trên Vercel). */

const CANVAS_SIZE = 280;
const CONFIDENCE_THRESHOLD = 0.6;
const ORT_WASM_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

let metadata = null;
const sessions = {};
let selectedModelId = null;
let lastResults = null;
let isDrawing = false;
let lastPoint = null;
let uploadedImage = null;
let modelsReady = false;

// DOM elements
const drawCanvas = document.getElementById("draw-canvas");
const drawCtx = drawCanvas.getContext("2d", { willReadFrequently: true });
const previewCanvas = document.getElementById("preview-canvas");
const previewCtx = previewCanvas.getContext("2d");
const brushInput = document.getElementById("brush-size");
const brushValue = document.getElementById("brush-value");
const autoPredictEl = document.getElementById("auto-predict");
const btnPredict = document.getElementById("btn-predict");
const btnClear = document.getElementById("btn-clear");
const fileInput = document.getElementById("file-input");
const modelSelect = document.getElementById("model-select");
const statusBadge = document.getElementById("status-badge");
const predDigitEl = document.getElementById("pred-digit");
const predConfEl = document.getElementById("pred-conf");
const lowConfWarningEl = document.getElementById("low-conf-warning");
const probBarsContainer = document.getElementById("prob-bars");
const cmpTbody = document.getElementById("cmp-tbody");

// ---------------------------------------------------------------------------
// UI initialization helpers
// ---------------------------------------------------------------------------
function initCanvas() {
  drawCtx.fillStyle = "#000000";
  drawCtx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
  drawCtx.lineCap = "round";
  drawCtx.lineJoin = "round";
  previewCtx.fillStyle = "#000000";
  previewCtx.fillRect(0, 0, 28, 28);
}

function initProbBars() {
  probBarsContainer.innerHTML = "";
  for (let d = 0; d < 10; d++) {
    const row = document.createElement("div");
    row.className = "prob-row";
    row.id = `prob-row-${d}`;
    row.innerHTML = `
      <span class="prob-label">${d}</span>
      <div class="prob-track"><div class="prob-fill" id="prob-fill-${d}"></div></div>
      <span class="prob-pct" id="prob-pct-${d}">0.0%</span>
    `;
    probBarsContainer.appendChild(row);
  }
}

function renderProbBars(probs, topDigit) {
  for (let d = 0; d < 10; d++) {
    const p = probs ? probs[d] : 0;
    const row = document.getElementById(`prob-row-${d}`);
    const fill = document.getElementById(`prob-fill-${d}`);
    const pct = document.getElementById(`prob-pct-${d}`);
    row.classList.toggle("top", topDigit !== null && d === topDigit);
    fill.style.width = `${(p * 100).toFixed(2)}%`;
    pct.textContent = `${(p * 100).toFixed(1)}%`;
  }
}

function renderComparisonTable(results) {
  if (!metadata) return;
  cmpTbody.innerHTML = "";
  for (const m of metadata.models) {
    const tr = document.createElement("tr");
    if (m.id === selectedModelId) tr.className = "active";
    const r = results && results[m.id];
    const predText =
      r && !r.isEmpty
        ? `Số ${r.digit} (${(r.confidence * 100).toFixed(1)}%)`
        : "—";
    tr.innerHTML = `
      <td>${m.display_name}</td>
      <td>${(m.test_acc * 100).toFixed(2)}%</td>
      <td>${m.num_params.toLocaleString("en-US")}</td>
      <td>${predText}</td>
    `;
    cmpTbody.appendChild(tr);
  }
}

function setStatus(text, kind) {
  statusBadge.textContent = text;
  statusBadge.className = `status-badge ${kind}`;
}

function softmax(logits) {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  return exps.map((e) => e / sum);
}

// ---------------------------------------------------------------------------
// Preprocessing (ports preprocess_image_for_mnist from src/predict.py)
// ---------------------------------------------------------------------------
function toGrayscaleArray(sourceEl, width, height) {
  const off = document.createElement("canvas");
  off.width = width;
  off.height = height;
  const ctx = off.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(sourceEl, 0, 0, width, height);
  const imgData = ctx.getImageData(0, 0, width, height).data;

  // Estimate foreground brightness on non-transparent pixels
  let fgSum = 0;
  let fgCount = 0;
  let hasAlpha = false;
  for (let i = 0; i < imgData.length; i += 4) {
    const a = imgData[i + 3];
    if (a < 250) hasAlpha = true;
    if (a > 20) {
      fgSum += 0.299 * imgData[i] + 0.587 * imgData[i + 1] + 0.114 * imgData[i + 2];
      fgCount++;
    }
  }
  const bgVal = hasAlpha && fgCount > 0 && fgSum / fgCount > 127 ? 0 : hasAlpha ? 255 : 0;

  const gray = new Uint8Array(width * height);
  for (let i = 0, p = 0; i < imgData.length; i += 4, p++) {
    const lum = 0.299 * imgData[i] + 0.587 * imgData[i + 1] + 0.114 * imgData[i + 2];
    if (hasAlpha) {
      const alpha = imgData[i + 3] / 255;
      gray[p] = Math.round(alpha * lum + (1 - alpha) * bgVal);
    } else {
      gray[p] = Math.round(lum);
    }
  }
  return gray;
}

function centerByMass(arr28) {
  let totalMass = 0;
  let sumX = 0;
  let sumY = 0;
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const v = arr28[y * 28 + x];
      totalMass += v;
      sumX += x * v;
      sumY += y * v;
    }
  }
  if (totalMass <= 1e-6) return arr28;
  const cx = sumX / totalMass;
  const cy = sumY / totalMass;
  const shiftX = Math.round(13.5 - cx);
  const shiftY = Math.round(13.5 - cy);

  const out = new Uint8Array(28 * 28);
  for (let y = 0; y < 28; y++) {
    const ny = y + shiftY;
    if (ny < 0 || ny >= 28) continue;
    for (let x = 0; x < 28; x++) {
      const nx = x + shiftX;
      if (nx < 0 || nx >= 28) continue;
      out[ny * 28 + nx] = arr28[y * 28 + x];
    }
  }
  return out;
}

function preprocessSource(sourceEl, srcW, srcH) {
  const mean = metadata ? metadata.mnist_mean : 0.1307;
  const std = metadata ? metadata.mnist_std : 0.3081;

  const gray = toGrayscaleArray(sourceEl, srcW, srcH);

  // Auto-invert if border average indicates light background (paper photo / Paint)
  let borderSum = 0;
  let borderCount = 0;
  for (let x = 0; x < srcW; x++) {
    borderSum += gray[x] + gray[(srcH - 1) * srcW + x];
    borderCount += 2;
  }
  for (let y = 0; y < srcH; y++) {
    borderSum += gray[y * srcW] + gray[y * srcW + (srcW - 1)];
    borderCount += 2;
  }
  const invert = borderSum / borderCount > 127;

  let minX = srcW;
  let minY = srcH;
  let maxX = -1;
  let maxY = -1;
  const clean = new Uint8Array(srcW * srcH);
  for (let y = 0; y < srcH; y++) {
    for (let x = 0; x < srcW; x++) {
      const idx = y * srcW + x;
      let v = invert ? 255 - gray[idx] : gray[idx];
      if (v < 20) v = 0;
      clean[idx] = v;
      if (v > 25) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX < minX || maxY < minY) {
    return { isEmpty: true, preview: new Uint8Array(784), tensorData: null };
  }

  const cropW = maxX - minX + 1;
  const cropH = maxY - minY + 1;

  // Put cropped region on an offscreen canvas
  const cropCanvas = document.createElement("canvas");
  cropCanvas.width = cropW;
  cropCanvas.height = cropH;
  const cropCtx = cropCanvas.getContext("2d");
  const cropImg = cropCtx.createImageData(cropW, cropH);
  for (let y = 0; y < cropH; y++) {
    for (let x = 0; x < cropW; x++) {
      const v = clean[(minY + y) * srcW + (minX + x)];
      const p = (y * cropW + x) * 4;
      cropImg.data[p] = v;
      cropImg.data[p + 1] = v;
      cropImg.data[p + 2] = v;
      cropImg.data[p + 3] = 255;
    }
  }
  cropCtx.putImageData(cropImg, 0, 0);

  // Resize keeping aspect ratio so longest side is 20px (MNIST convention)
  const scale = 20 / Math.max(cropW, cropH);
  const newW = Math.max(1, Math.round(cropW * scale));
  const newH = Math.max(1, Math.round(cropH * scale));

  const c28 = document.createElement("canvas");
  c28.width = 28;
  c28.height = 28;
  const ctx28 = c28.getContext("2d", { willReadFrequently: true });
  ctx28.fillStyle = "#000000";
  ctx28.fillRect(0, 0, 28, 28);
  ctx28.imageSmoothingEnabled = true;
  ctx28.imageSmoothingQuality = "high";
  const pasteX = Math.floor((28 - newW) / 2);
  const pasteY = Math.floor((28 - newH) / 2);
  ctx28.drawImage(cropCanvas, pasteX, pasteY, newW, newH);

  const d28 = ctx28.getImageData(0, 0, 28, 28).data;
  const arr28 = new Uint8Array(784);
  for (let i = 0; i < 784; i++) {
    arr28[i] = d28[i * 4];
  }

  const centered = centerByMass(arr28);

  // Mild contrast stretch if stroke is dim
  let maxVal = 0;
  for (let i = 0; i < 784; i++) {
    if (centered[i] > maxVal) maxVal = centered[i];
  }
  if (maxVal > 0 && maxVal < 220) {
    const factor = 255 / maxVal;
    for (let i = 0; i < 784; i++) {
      centered[i] = Math.min(255, Math.round(centered[i] * factor));
    }
  }

  const tensorData = new Float32Array(784);
  for (let i = 0; i < 784; i++) {
    tensorData[i] = (centered[i] / 255.0 - mean) / std;
  }

  return { isEmpty: false, preview: centered, tensorData };
}

function drawPreview(previewArr) {
  const img = previewCtx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = previewArr[i];
    const p = i * 4;
    img.data[p] = v;
    img.data[p + 1] = v;
    img.data[p + 2] = v;
    img.data[p + 3] = 255;
  }
  previewCtx.putImageData(img, 0, 0);
}

// ---------------------------------------------------------------------------
// Inference
// ---------------------------------------------------------------------------
async function runPrediction() {
  if (!modelsReady) return;

  const source = uploadedImage ? uploadedImage : drawCanvas;
  const srcW = uploadedImage ? uploadedImage.naturalWidth : CANVAS_SIZE;
  const srcH = uploadedImage ? uploadedImage.naturalHeight : CANVAS_SIZE;
  const { isEmpty, preview, tensorData } = preprocessSource(source, srcW, srcH);

  drawPreview(preview);

  if (isEmpty) {
    lastResults = null;
    predDigitEl.textContent = "—";
    predDigitEl.classList.remove("low-conf");
    predConfEl.textContent = "Chưa phát hiện nét vẽ nào.";
    lowConfWarningEl.classList.add("hidden");
    renderProbBars(null, null);
    renderComparisonTable(null);
    return;
  }

  const inputTensor = new ort.Tensor("float32", tensorData, [1, 1, 28, 28]);
  const results = {};

  for (const m of metadata.models) {
    const session = sessions[m.id];
    const feeds = { [session.inputNames[0]]: inputTensor };
    const outputMap = await session.run(feeds);
    const logits = outputMap[session.outputNames[0]].data;
    const probs = softmax(logits);
    let bestDigit = 0;
    let bestProb = probs[0];
    for (let d = 1; d < 10; d++) {
      if (probs[d] > bestProb) {
        bestProb = probs[d];
        bestDigit = d;
      }
    }
    results[m.id] = {
      isEmpty: false,
      digit: bestDigit,
      confidence: bestProb,
      probs,
    };
  }

  lastResults = results;
  renderSelectedResult();
  renderComparisonTable(results);
}

function renderSelectedResult() {
  if (!lastResults || !lastResults[selectedModelId]) return;
  const r = lastResults[selectedModelId];
  const meta = metadata.models.find((m) => m.id === selectedModelId);
  const confPct = r.confidence * 100;
  const isLow = r.confidence < CONFIDENCE_THRESHOLD;

  predDigitEl.textContent = String(r.digit);
  predDigitEl.classList.toggle("low-conf", isLow);
  predConfEl.textContent = `Độ tin cậy: ${confPct.toFixed(2)}% • Mô hình: ${meta.display_name}`;
  lowConfWarningEl.classList.toggle("hidden", !isLow);
  renderProbBars(r.probs, r.digit);
}

// ---------------------------------------------------------------------------
// Drawing events (mouse + touch via Pointer Events)
// ---------------------------------------------------------------------------
function getCanvasPoint(evt) {
  const rect = drawCanvas.getBoundingClientRect();
  return {
    x: ((evt.clientX - rect.left) / rect.width) * CANVAS_SIZE,
    y: ((evt.clientY - rect.top) / rect.height) * CANVAS_SIZE,
  };
}

function paintDot(x, y, size) {
  drawCtx.fillStyle = "#FFFFFF";
  drawCtx.beginPath();
  drawCtx.arc(x, y, size / 2, 0, Math.PI * 2);
  drawCtx.fill();
}

function handlePointerDown(evt) {
  evt.preventDefault();
  if (uploadedImage) clearCanvas();
  drawCanvas.setPointerCapture(evt.pointerId);
  isDrawing = true;
  const pt = getCanvasPoint(evt);
  lastPoint = pt;
  paintDot(pt.x, pt.y, Number(brushInput.value));
}

function handlePointerMove(evt) {
  if (!isDrawing || !lastPoint) return;
  evt.preventDefault();
  const pt = getCanvasPoint(evt);
  const size = Number(brushInput.value);
  drawCtx.strokeStyle = "#FFFFFF";
  drawCtx.lineWidth = size;
  drawCtx.beginPath();
  drawCtx.moveTo(lastPoint.x, lastPoint.y);
  drawCtx.lineTo(pt.x, pt.y);
  drawCtx.stroke();
  paintDot(pt.x, pt.y, size);
  lastPoint = pt;
}

function handlePointerUp() {
  if (!isDrawing) return;
  isDrawing = false;
  lastPoint = null;
  if (autoPredictEl.checked) {
    runPrediction();
  }
}

function clearCanvas() {
  uploadedImage = null;
  lastResults = null;
  fileInput.value = "";
  initCanvas();
  predDigitEl.textContent = "—";
  predDigitEl.classList.remove("low-conf");
  predConfEl.textContent = "Hãy vẽ một chữ số từ 0 đến 9 hoặc tải ảnh lên.";
  lowConfWarningEl.classList.add("hidden");
  renderProbBars(null, null);
  renderComparisonTable(null);
}

function handleFileUpload(evt) {
  const file = evt.target.files && evt.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    const img = new Image();
    img.onload = () => {
      uploadedImage = img;
      // Display contained preview on drawing canvas
      drawCtx.fillStyle = "#000000";
      drawCtx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
      const scale = Math.min(CANVAS_SIZE / img.naturalWidth, CANVAS_SIZE / img.naturalHeight);
      const dw = img.naturalWidth * scale;
      const dh = img.naturalHeight * scale;
      drawCtx.drawImage(img, (CANVAS_SIZE - dw) / 2, (CANVAS_SIZE - dh) / 2, dw, dh);
      runPrediction();
    };
    img.src = reader.result;
  };
  reader.readAsDataURL(file);
}

// ---------------------------------------------------------------------------
// Bootstrap
// ---------------------------------------------------------------------------
async function bootstrap() {
  initCanvas();
  initProbBars();
  btnPredict.disabled = true;

  brushInput.addEventListener("input", () => {
    brushValue.textContent = `${brushInput.value} px`;
  });
  drawCanvas.addEventListener("pointerdown", handlePointerDown);
  drawCanvas.addEventListener("pointermove", handlePointerMove);
  drawCanvas.addEventListener("pointerup", handlePointerUp);
  drawCanvas.addEventListener("pointercancel", handlePointerUp);
  btnPredict.addEventListener("click", runPrediction);
  btnClear.addEventListener("click", clearCanvas);
  fileInput.addEventListener("change", handleFileUpload);
  modelSelect.addEventListener("change", () => {
    selectedModelId = modelSelect.value;
    if (lastResults) {
      renderSelectedResult();
      renderComparisonTable(lastResults);
    } else {
      renderComparisonTable(null);
    }
  });

  try {
    if (typeof ort === "undefined") {
      throw new Error("Không tải được thư viện ONNX Runtime Web từ CDN.");
    }
    ort.env.wasm.wasmPaths = ORT_WASM_CDN;
    ort.env.wasm.numThreads = 1;

    const resp = await fetch("./models/metadata.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status} khi đọc metadata.json`);
    metadata = await resp.json();

    modelSelect.innerHTML = "";
    for (const m of metadata.models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `${m.display_name} (Test: ${(m.test_acc * 100).toFixed(2)}%)`;
      modelSelect.appendChild(opt);
    }
    selectedModelId = metadata.default_model || metadata.models[0].id;
    modelSelect.value = selectedModelId;
    renderComparisonTable(null);

    // Load all 4 ONNX models in parallel
    await Promise.all(
      metadata.models.map(async (m) => {
        sessions[m.id] = await ort.InferenceSession.create(m.path, {
          executionProviders: ["wasm"],
        });
      })
    );

    modelsReady = true;
    btnPredict.disabled = false;
    setStatus(`Sẵn sàng (${metadata.models.length} mô hình ONNX)`, "ready");
  } catch (err) {
    console.error(err);
    setStatus("Lỗi tải mô hình", "error");
    predConfEl.textContent = `Không khởi tạo được mô hình: ${err.message}`;
  }
}

window.addEventListener("DOMContentLoaded", bootstrap);
