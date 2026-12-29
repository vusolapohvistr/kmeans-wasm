const MAX_EDGE = 480;
const DEFAULT_PALETTE_SIZE = 16;
const MAX_ITERATIONS = 30;
const REPEATS = 3;
const DEFAULT_SEED = 0x12345678;
const RGB_STRIDE = 3;
const RGBA_STRIDE = 4;

const panel = document.querySelector("#comparison-panel");
const title = document.querySelector("#comparison-title");
const imageInput = document.querySelector("#image-input");
const paletteSelect = document.querySelector("#palette-size");
const colorSpaceSelect = document.querySelector("#color-space-select");
const seedInput = document.querySelector("#seed-input");
const ditherToggle = document.querySelector("#dither-toggle");
const downloadButton = document.querySelector("#download-btn");
const copyCssButton = document.querySelector("#copy-css-btn");
const paletteSwatches = document.querySelector("#palette-swatches");
const paletteDistribution = document.querySelector("#palette-distribution");
const paletteCountLabel = document.querySelector("#palette-count");
const mseValue = document.querySelector("#mse-value");
const rgbLabel = document.querySelector("#rgb-label");
const emeansLabel = document.querySelector("#emeans-label");

const gpuBenchBtn = document.querySelector("#gpu-bench-btn");
const gpuCountSelect = document.querySelector("#gpu-count");
const gpuMetricSelect = document.querySelector("#gpu-metric");
const gpuBenchOutput = document.querySelector("#gpu-bench-output");

const sourceCanvas = document.querySelector("#source-canvas");
const rgbCanvas = document.querySelector("#rgb-canvas");
const rgbaCanvas = document.querySelector("#rgba-canvas");
const emeansCanvas = document.querySelector("#emeans-canvas");
const skmeansCanvas = document.querySelector("#skmeans-canvas");
const sourceContext = sourceCanvas.getContext("2d", { willReadFrequently: true });
const rgbContext = rgbCanvas.getContext("2d");
const rgbaContext = rgbaCanvas.getContext("2d");
const emeansContext = emeansCanvas.getContext("2d");
const skmeansContext = skmeansCanvas.getContext("2d");
const status = document.querySelector("#status");
const timingRows = document.querySelector("#timing-rows");
const timings = [];

let wasm = null;
let activeImage = null;
let activePalettes = null;
let activeSwatchEntries = [];
let runToken = 0;

function setStatus(message, isError = false) {
  status.textContent = message;
  status.classList.toggle("error", isError);
}

function yieldToBrowser() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

function formatTime(milliseconds) {
  return milliseconds < 1
    ? `${Math.round(milliseconds * 1000)} µs`
    : `${milliseconds.toFixed(milliseconds < 10 ? 2 : 1)} ms`;
}

function formatRatio(ratio) {
  return `${ratio.toFixed(2)}×`;
}

function median(samples) {
  const sorted = [...samples].sort((left, right) => left - right);
  return sorted[Math.floor(sorted.length / 2)];
}

function currentSeed() {
  const parsed = Number(seedInput?.value);
  return Number.isFinite(parsed) ? parsed >>> 0 : DEFAULT_SEED;
}

function currentColorSpace() {
  return colorSpaceSelect?.value === "oklab" ? "oklab" : "srgb";
}

function seededRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function runWithSeed(seed, operation) {
  const originalRandom = Math.random;
  Math.random = seededRandom(seed);
  try {
    return operation();
  } finally {
    Math.random = originalRandom;
  }
}

function measure(seed, operation) {
  let result;
  runWithSeed(seed, () => {
    result = operation();
  });

  const samples = [];
  for (let run = 0; run < REPEATS; run += 1) {
    const start = performance.now();
    runWithSeed(seed, () => {
      result = operation();
    });
    samples.push(performance.now() - start);
  }

  return { milliseconds: median(samples), result };
}

function loadImage(src = "./assets/blue-marble.jpg") {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("The demo image could not be loaded."));
    image.src = src;
  });
}

function prepareImage(image) {
  const scale = Math.min(1, MAX_EDGE / Math.max(image.naturalWidth, image.naturalHeight));
  const width = Math.max(1, Math.round(image.naturalWidth * scale));
  const height = Math.max(1, Math.round(image.naturalHeight * scale));

  for (const canvas of [sourceCanvas, rgbCanvas, rgbaCanvas, emeansCanvas, skmeansCanvas]) {
    canvas.width = width;
    canvas.height = height;
  }

  sourceContext.drawImage(image, 0, 0, width, height);
  const imageData = sourceContext.getImageData(0, 0, width, height);
  // Uint8ClampedArray is accepted directly by kmeans_rgba and apply_palette.
  const rgba = imageData.data;
  const pixelCount = width * height;
  const rgb = new Uint8Array(pixelCount * RGB_STRIDE);
  const points = new Array(pixelCount);

  for (let index = 0; index < pixelCount; index += 1) {
    const rgbaOffset = index * RGBA_STRIDE;
    const rgbOffset = index * RGB_STRIDE;
    const point = [rgba[rgbaOffset], rgba[rgbaOffset + 1], rgba[rgbaOffset + 2]];
    rgb[rgbOffset] = point[0];
    rgb[rgbOffset + 1] = point[1];
    rgb[rgbOffset + 2] = point[2];
    points[index] = point;
  }

  document.querySelector("#source-size").textContent = `${width} × ${height}`;
  return { rgb, rgba, points, width, height };
}

function mapPalettePixels(pixels, width, height, stride, palette, dithered, colorSpace) {
  if (dithered) {
    return colorSpace === "oklab" && stride === RGB_STRIDE
      ? wasm.apply_palette_dithered_oklab(pixels, width, height, palette, stride)
      : wasm.apply_palette_dithered(pixels, width, height, palette, stride);
  }
  if (colorSpace === "oklab" && stride === RGB_STRIDE) {
    return wasm.apply_palette_oklab(pixels, palette, stride);
  }
  return wasm.apply_palette(pixels, palette, stride);
}

function renderPaletteResult(context, width, height, pixels, stride, palette, dithered, colorSpace) {
  const output = context.createImageData(width, height);
  const mapped = mapPalettePixels(pixels, width, height, stride, palette, dithered, colorSpace);
  output.data.set(mapped);
  context.putImageData(output, 0, 0);
  return mapped;
}

function computeRgbMse(sourceRgb, mappedRgba) {
  const pixelCount = sourceRgb.length / RGB_STRIDE;
  if (pixelCount === 0) return 0;
  let sum = 0;
  for (let i = 0; i < pixelCount; i += 1) {
    const s = i * RGB_STRIDE;
    const m = i * RGBA_STRIDE;
    const dr = sourceRgb[s] - mappedRgba[m];
    const dg = sourceRgb[s + 1] - mappedRgba[m + 1];
    const db = sourceRgb[s + 2] - mappedRgba[m + 2];
    sum += dr * dr + dg * dg + db * db;
  }
  return sum / (pixelCount * 3);
}

function renderAssignedResult(context, width, height, stride, palette, assignments) {
  const output = context.createImageData(width, height);

  for (let pixel = 0; pixel < width * height; pixel += 1) {
    const outputOffset = pixel * RGBA_STRIDE;
    const paletteOffset = assignments[pixel] * stride;

    for (let channel = 0; channel < RGB_STRIDE; channel += 1) {
      output.data[outputOffset + channel] = palette[paletteOffset + channel];
    }
    output.data[outputOffset + 3] = stride === RGBA_STRIDE ? palette[paletteOffset + 3] : 255;
  }

  context.putImageData(output, 0, 0);
}

function clampChannel(value) {
  return Math.max(0, Math.min(255, Math.round(value)));
}

function skmeansPalette(centroids, paletteSize) {
  const palette = new Uint8Array(paletteSize * RGB_STRIDE);
  for (let index = 0; index < paletteSize; index += 1) {
    const centroid = centroids[index] ?? [0, 0, 0];
    const offset = index * RGB_STRIDE;
    for (let channel = 0; channel < RGB_STRIDE; channel += 1) {
      palette[offset + channel] = clampChannel(centroid[channel]);
    }
  }
  return palette;
}

function toHex(r, g, b) {
  return `#${[r, g, b].map((c) => c.toString(16).padStart(2, "0")).join("")}`;
}

function renderSwatches(rgbPixels, palette) {
  const k = palette.length / RGB_STRIDE;
  const indices = wasm.apply_palette_indices(rgbPixels, palette, RGB_STRIDE);
  const counts = new Uint32Array(k);
  for (let i = 0; i < indices.length; i += 1) {
    counts[indices[i]] += 1;
  }
  const total = indices.length || 1;
  const entries = [];
  for (let i = 0; i < k; i += 1) {
    const offset = i * RGB_STRIDE;
    const hex = toHex(palette[offset], palette[offset + 1], palette[offset + 2]);
    entries.push({
      hex,
      count: counts[i],
      pct: (counts[i] / total) * 100,
    });
  }
  entries.sort((a, b) => b.count - a.count);
  activeSwatchEntries = entries;

  const segments = [];
  const buttons = [];
  for (const entry of entries) {
    const segment = document.createElement("span");
    segment.className = "dist-seg";
    segment.style.backgroundColor = entry.hex;
    segment.style.flexGrow = String(Math.max(entry.count, 1));
    segment.title = `${entry.hex} (${entry.pct.toFixed(1)}%)`;
    segments.push(segment);

    const swatch = document.createElement("button");
    swatch.type = "button";
    swatch.className = "swatch";
    swatch.title = `${entry.hex} · ${entry.pct.toFixed(1)}%`;
    swatch.setAttribute?.("aria-label", `Copy palette color ${entry.hex}, ${entry.pct.toFixed(1)} percent`);
    swatch.style.backgroundColor = entry.hex;
    swatch.addEventListener("click", async () => {
      try {
        await globalThis.navigator?.clipboard?.writeText(entry.hex);
        setStatus(`Copied ${entry.hex} (${entry.pct.toFixed(1)}%) to clipboard.`);
      } catch {
        setStatus(`Palette color: ${entry.hex} (${entry.pct.toFixed(1)}%)`);
      }
    });
    buttons.push(swatch);
  }
  paletteDistribution?.replaceChildren(...segments);
  paletteSwatches.replaceChildren(...buttons);
}

function recordTiming({ method, input, timeId, milliseconds, cost, baseline }) {
  document.querySelector(timeId).textContent = formatTime(milliseconds);
  timings.push({ method, input, timeId, milliseconds, cost, baseline });
  renderTimings();
}

function renderTimings() {
  const reference = timings.find((timing) => timing.baseline) ?? timings[0];

  timingRows.replaceChildren(
    ...timings.map(({ method, input, milliseconds, cost }) => {
      const row = document.createElement("tr");
      const ratio = reference.milliseconds / milliseconds;
      const last = cost ?? formatRatio(ratio);
      for (const [text, className] of [
        [method, "method"],
        [input, "input"],
        [formatTime(milliseconds), "time"],
        [last, "ratio"],
      ]) {
        const cell = document.createElement("td");
        cell.className = className;
        cell.textContent = text;
        row.append(cell);
      }

      return row;
    }),
  );
}

function remapCachedPalettes() {
  if (!wasm || !activeImage || !activePalettes) return;
  const dithered = Boolean(ditherToggle?.checked);
  const { rgb, rgba, width, height } = activeImage;
  const { colorSpace } = activePalettes;

  const start = performance.now();
  const rgbMapped = renderPaletteResult(
    rgbContext,
    width,
    height,
    rgb,
    RGB_STRIDE,
    activePalettes.rgb,
    dithered,
    colorSpace,
  );
  const mapMs = performance.now() - start;

  renderPaletteResult(rgbaContext, width, height, rgba, RGBA_STRIDE, activePalettes.rgba, dithered, "srgb");
  renderPaletteResult(
    emeansContext,
    width,
    height,
    rgb,
    RGB_STRIDE,
    activePalettes.emeans,
    dithered,
    colorSpace,
  );

  const mse = computeRgbMse(rgb, rgbMapped);
  mseValue.textContent = mse.toFixed(1);

  const mapName = dithered
    ? colorSpace === "oklab"
      ? "apply_palette_dithered_oklab"
      : "apply_palette_dithered"
    : colorSpace === "oklab"
      ? "apply_palette_oklab"
      : "apply_palette";
  document.querySelector("#map-time").textContent = formatTime(mapMs);
  const mapEntry = timings.find((t) => t.timeId === "#map-time");
  if (mapEntry) {
    mapEntry.method = mapName;
    mapEntry.milliseconds = mapMs;
    mapEntry.cost = `+${formatTime(mapMs)} on top`;
    renderTimings();
  }
  setStatus(`All four results ready (${dithered ? "dithered" : colorSpace} remap in ${formatTime(mapMs)}).`);
}

async function runComparison() {
  if (!wasm || !activeImage) return;

  const token = ++runToken;
  const paletteSize = Number(paletteSelect?.value) || DEFAULT_PALETTE_SIZE;
  const dithered = Boolean(ditherToggle?.checked);
  const colorSpace = currentColorSpace();
  const seed = currentSeed();
  const isOklab = colorSpace === "oklab";
  const rgbMethod = isOklab ? "kmeans_oklab" : "kmeans_rgb";
  const emeansMethod = isOklab ? "emeans_oklab" : "emeans_rgb";
  const mapMethod = dithered
    ? isOklab
      ? "apply_palette_dithered_oklab"
      : "apply_palette_dithered"
    : isOklab
      ? "apply_palette_oklab"
      : "apply_palette";

  rgbLabel.textContent = rgbMethod;
  emeansLabel.textContent = emeansMethod;
  paletteCountLabel.textContent = `${paletteSize} colors`;
  timings.length = 0;

  const { rgb, rgba, points, width, height } = activeImage;

  setStatus(`Clustering with ${rgbMethod}…`);
  await yieldToBrowser();
  if (token !== runToken) return;

  const rgbRun = measure(seed, () =>
    isOklab
      ? wasm.kmeans_oklab(rgb, paletteSize, MAX_ITERATIONS, undefined, seed)
      : wasm.kmeans_rgb(rgb, paletteSize, MAX_ITERATIONS, 0.1, seed),
  );
  const rgbMapped = renderPaletteResult(
    rgbContext,
    width,
    height,
    rgb,
    RGB_STRIDE,
    rgbRun.result,
    dithered,
    colorSpace,
  );
  mseValue.textContent = computeRgbMse(rgb, rgbMapped).toFixed(1);
  renderSwatches(rgb, rgbRun.result);
  recordTiming({
    baseline: true,
    method: rgbMethod,
    input: "3 × u8",
    timeId: "#rgb-time",
    milliseconds: rgbRun.milliseconds,
  });

  const mapRun = measure(seed, () =>
    mapPalettePixels(rgb, width, height, RGB_STRIDE, rgbRun.result, dithered, colorSpace),
  );
  recordTiming({
    method: mapMethod,
    input: "3 × u8",
    timeId: "#map-time",
    milliseconds: mapRun.milliseconds,
    cost: `+${formatTime(mapRun.milliseconds)} on top`,
  });

  setStatus("Clustering with kmeans_rgba…");
  await yieldToBrowser();
  if (token !== runToken) return;

  const rgbaRun = measure(seed, () =>
    wasm.kmeans_rgba(rgba, paletteSize, MAX_ITERATIONS, 0.1, seed),
  );
  renderPaletteResult(rgbaContext, width, height, rgba, RGBA_STRIDE, rgbaRun.result, dithered, "srgb");
  recordTiming({
    method: "kmeans_rgba",
    input: "4 × u8",
    timeId: "#rgba-time",
    milliseconds: rgbaRun.milliseconds,
  });

  setStatus(`Clustering with ${emeansMethod}…`);
  await yieldToBrowser();
  if (token !== runToken) return;

  const emeansRun = measure(seed, () =>
    isOklab
      ? wasm.emeans_oklab(rgb, paletteSize, undefined, undefined, seed)
      : wasm.emeans_rgb(rgb, paletteSize, undefined, undefined, seed),
  );
  renderPaletteResult(
    emeansContext,
    width,
    height,
    rgb,
    RGB_STRIDE,
    emeansRun.result,
    dithered,
    colorSpace,
  );
  recordTiming({
    method: emeansMethod,
    input: "3 × u8",
    timeId: "#emeans-time",
    milliseconds: emeansRun.milliseconds,
  });

  setStatus("Running skmeans for comparison…");
  await yieldToBrowser();
  if (token !== runToken) return;

  const skmeansRun = measure(seed, () =>
    window.skmeans(points, paletteSize, undefined, MAX_ITERATIONS),
  );
  const skPalette = skmeansPalette(skmeansRun.result.centroids, paletteSize);
  renderAssignedResult(
    skmeansContext,
    width,
    height,
    RGB_STRIDE,
    skPalette,
    skmeansRun.result.idxs,
  );
  recordTiming({
    method: "skmeans",
    input: "3 × number",
    timeId: "#skmeans-time",
    milliseconds: skmeansRun.milliseconds,
  });

  activePalettes = {
    rgb: rgbRun.result,
    rgba: rgbaRun.result,
    emeans: emeansRun.result,
    skmeans: skPalette,
    colorSpace,
  };

  setStatus("All four results ready.");
}

async function runGpuBenchmark() {
  if (!wasm || !gpuBenchOutput) return;
  const n = Number(gpuCountSelect?.value) || 8192;
  const d = 128;
  const k = 32;
  const metric = gpuMetricSelect?.value === "cosine" ? "cosine" : "euclidean";
  gpuBenchOutput.textContent = `Generating ${n} × ${d} vectors (${metric})…`;
  await yieldToBrowser();

  let state = 1337 >>> 0;
  const data = new Float32Array(n * d);
  for (let i = 0; i < data.length; i += 1) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    data[i] = ((state >>> 8) / 16777216) * 2 - 1;
  }

  const lines = [`Shape: ${n.toLocaleString()} × ${d} float32, k = ${k}, metric = ${metric}`];

  const tK0 = performance.now();
  const kRes =
    metric === "cosine"
      ? wasm.kmeans_cosine_f32(data, d, k, 15, 1e-4, 42)
      : wasm.kmeans_f32(data, d, k, 15, 1e-4, 42);
  const tK = performance.now() - tK0;
  lines.push(`WASM ${metric === "cosine" ? "kmeans_cosine_f32" : "kmeans_f32"}: ${formatTime(tK)} (${kRes.it} iters)`);

  const tE0 = performance.now();
  const eRes =
    metric === "cosine"
      ? wasm.emeans_cosine_f32(data, d, k, 5, null, 42)
      : wasm.emeans_f32(data, d, k, 5, null, 42);
  const tE = performance.now() - tE0;
  lines.push(`WASM ${metric === "cosine" ? "emeans_cosine_f32" : "emeans_f32"}: ${formatTime(tE)} (${eRes.it} epochs)`);

  try {
    const gpuCore = await import("./wasm/gpu-core.mjs");
    const supported = await gpuCore.isWebGpuSupported();
    if (!supported) {
      lines.push("WebGPU: unavailable in this browser (automatic WASM fallback active).");
    } else {
      const tG0 = performance.now();
      const gRes = await gpuCore.kmeansF32GpuImpl(
        data,
        d,
        k,
        { metric, maxIter: 15, convergenceThreshold: 1e-4, seed: 42, minWorkForGpu: 0 },
        () => Promise.resolve(wasm),
      );
      const tG = performance.now() - tG0;
      lines.push(
        `WebGPU kmeans_f32_gpu (${gRes.backend}): ${formatTime(tG)} (${gRes.it} iters, inertia ${gRes.inertia.toFixed(1)})`,
      );
    }
  } catch (err) {
    lines.push(`WebGPU error: ${err?.message ?? err}`);
  }

  gpuBenchOutput.textContent = lines.join("\n");
}

async function handleImageFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  const objectUrl = URL.createObjectURL(file);
  try {
    const loaded = await loadImage(objectUrl);
    title.textContent = file.name;
    activeImage = prepareImage(loaded);
    activePalettes = null;
    await runComparison();
  } catch (error) {
    setStatus(`Could not load image: ${error.message ?? error}`, true);
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

function wireControls() {
  imageInput?.addEventListener("change", (event) => {
    const file = event.target?.files?.[0];
    if (file) void handleImageFile(file);
  });

  paletteSelect?.addEventListener("change", () => {
    void runComparison();
  });

  colorSpaceSelect?.addEventListener("change", () => {
    void runComparison();
  });

  seedInput?.addEventListener("change", () => {
    void runComparison();
  });

  ditherToggle?.addEventListener("change", () => {
    if (activePalettes) {
      remapCachedPalettes();
    } else {
      void runComparison();
    }
  });

  copyCssButton?.addEventListener("click", async () => {
    if (activeSwatchEntries.length === 0) return;
    const css = `:root {\n${activeSwatchEntries
      .map((entry, idx) => `  --palette-${idx + 1}: ${entry.hex}; /* ${entry.pct.toFixed(1)}% */`)
      .join("\n")}\n}`;
    try {
      await globalThis.navigator?.clipboard?.writeText(css);
      setStatus("Copied CSS custom properties to clipboard.");
    } catch {
      setStatus("Generated CSS variables (clipboard unavailable).");
    }
  });

  downloadButton?.addEventListener("click", () => {
    if (typeof rgbCanvas.toDataURL !== "function") return;
    const link = document.createElement("a");
    const paletteSize = Number(paletteSelect?.value) || DEFAULT_PALETTE_SIZE;
    link.download = `quantized-${currentColorSpace()}-${paletteSize}.png`;
    link.href = rgbCanvas.toDataURL("image/png");
    link.click?.();
  });

  gpuBenchBtn?.addEventListener("click", () => {
    void runGpuBenchmark();
  });

  panel?.addEventListener("dragover", (event) => {
    event.preventDefault();
    panel.classList.add("drag-over");
  });
  panel?.addEventListener("dragleave", (event) => {
    if (event.relatedTarget && panel.contains?.(event.relatedTarget)) {
      return;
    }
    panel.classList.remove("drag-over");
  });
  panel?.addEventListener("drop", (event) => {
    event.preventDefault();
    panel.classList.remove("drag-over");
    const file = event.dataTransfer?.files?.[0];
    if (file) void handleImageFile(file);
  });
}

async function initialize() {
  try {
    wireControls();
    setStatus("Loading WebAssembly and the comparison image…");
    wasm = await import("./wasm/kmeans_wasm.js");
    await wasm.default();
    if (typeof window.skmeans !== "function") {
      throw new Error("The skmeans browser bundle did not load.");
    }

    activeImage = prepareImage(await loadImage());
    await runComparison();
  } catch (error) {
    setStatus(`Could not run the comparison: ${error.message ?? error}`, true);
  }
}

initialize();
