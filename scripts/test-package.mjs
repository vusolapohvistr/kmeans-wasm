#!/usr/bin/env node

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { resolve } from "node:path";

const PKG = resolve(import.meta.dirname, "..", "pkg");

// 1. Node ESM entry point (zero-config, synchronous top-level initSync)
const pkg = await import(new URL("../pkg/node.mjs", import.meta.url).href);

// 2. Node CJS require(esm) compatibility
const require = createRequire(import.meta.url);
const cjsPkg = require(resolve(PKG, "node.mjs"));
assert.equal(typeof cjsPkg.kmeans_rgb, "function");

// 3. Explicit ./web entry point
const webMod = await import(new URL("../pkg/kmeans_wasm.js", import.meta.url).href);
const wasmBytes = await readFile(resolve(PKG, "kmeans_wasm_bg.wasm"));
await webMod.default({ module_or_path: wasmBytes });
assert.equal(typeof webMod.kmeans_rgb, "function");

// 4. Zero-fetch ./inline entry point (async + sync init)
const inlineMod = await import(new URL("../pkg/inline.mjs", import.meta.url).href);
await inlineMod.default();
assert.equal(typeof inlineMod.initSync, "function");
inlineMod.initSync();
assert.equal(typeof inlineMod.kmeans_rgb, "function");
assert.equal(typeof inlineMod.kmeans_oklab, "function");
assert.equal(typeof inlineMod.extractPalette, "function");
assert.equal(typeof inlineMod.quantizeImageData, "function");

// 5. Uint8ClampedArray support across all packed entry points
const clamped = new Uint8ClampedArray([
  255, 0, 0, 255,
  250, 5, 5, 255,
  0, 255, 0, 255,
  5, 250, 5, 255,
  0, 0, 255, 128,
  5, 5, 250, 128,
]);
const rgbaPalette = pkg.kmeans_rgba(clamped, 3, 20, 0.1, 42);
assert.equal(rgbaPalette.length, 12);
const eRgbaPalette = pkg.emeans_rgba(clamped, 3, 5, null, 42);
assert.equal(eRgbaPalette.length, 12);

const mapped = pkg.apply_palette(clamped, rgbaPalette, 4);
assert.equal(mapped.length, clamped.length);
const indices = pkg.apply_palette_indices(clamped, rgbaPalette, 4);
assert.equal(indices.length, 6);
const dithered = pkg.apply_palette_dithered(clamped, 3, 2, rgbaPalette, 4);
assert.equal(dithered.length, clamped.length);

// 6. Flat TypedArray vector APIs (Float64Array & Float32Array)
const flat64 = new Float64Array([0, 0, 0, 1, 100, 100, 100, 101]);
const res64 = pkg.kmeans_f64(flat64, 2, 2, 50, 1e-6, 7);
assert.equal(res64.k, 2);
assert.equal(res64.dimensions, 2);
assert.ok(res64.centroids instanceof Float64Array);
assert.equal(res64.centroids.length, 4);
assert.ok(res64.idxs instanceof Uint32Array);
assert.equal(res64.idxs.length, 4);

const flat32 = new Float32Array([0, 0, 0, 1, 100, 100, 100, 101]);
const res32 = pkg.emeans_f32(flat32, 2, 2, 5, null, 7);
assert.equal(res32.k, 2);
assert.equal(res32.it, 5);
assert.ok(res32.centroids instanceof Float32Array);
assert.equal(res32.centroids.length, 4);

// 6b. OKLab, Cosine, assign_*, inertia_*, extractPalette, quantizeImageData
const rgbSample = new Uint8Array([
  255, 0, 0, 250, 5, 5,
  0, 255, 0, 5, 250, 5,
  0, 0, 255, 5, 5, 250,
]);
assert.equal(pkg.kmeans_oklab(rgbSample, 3, 20, undefined, 42).length, 9);
assert.equal(pkg.emeans_oklab(rgbSample, 3, 4, null, 42).length, 9);
assert.equal(pkg.apply_palette_oklab(rgbSample, pkg.kmeans_oklab(rgbSample, 3, 20, undefined, 42), 3).length, 24);

const assigned64 = pkg.assign_f64(flat64, res64.centroids, 2);
assert.equal(assigned64.length, 4);
const wcss64 = pkg.inertia_f64(flat64, res64.centroids, assigned64, 2);
assert.ok(Number.isFinite(wcss64) && wcss64 >= 0);

const assigned32 = pkg.assign_f32(flat32, res32.centroids, 2);
assert.equal(assigned32.length, 4);
const wcss32 = pkg.inertia_f32(flat32, res32.centroids, assigned32, 2);
assert.ok(Number.isFinite(wcss32) && wcss32 >= 0);

const cosData = new Float32Array([10, 0, 5, 0.1, 0, 9, 0.2, 4]);
const cosK = pkg.kmeans_cosine_f32(cosData, 2, 2, 20, 1e-6, 7);
assert.equal(cosK.centroids.length, 4);
const cosE = pkg.emeans_cosine_f32(cosData, 2, 2, 4, null, 7);
assert.equal(cosE.centroids.length, 4);

const entries = pkg.extractPalette(
  { data: clamped, width: 3, height: 2, colorSpace: "srgb" },
  3,
  { colorSpace: "oklab", algorithm: "kmeans", seed: 42 },
);
assert.equal(entries.length, 3);
assert.ok(entries[0].count >= entries[1].count && entries[1].count >= entries[2].count);
assert.ok(/^#[0-9a-f]{6}$/.test(entries[0].hex));

const quantized = pkg.quantizeImageData(
  { data: clamped, width: 3, height: 2, colorSpace: "srgb" },
  3,
  { colorSpace: "oklab", dither: false, seed: 42 },
);
assert.equal(quantized.width, 3);
assert.equal(quantized.height, 2);
assert.equal(quantized.data.length, clamped.length);

// 6c. Composable tensor(...) API across u8 ImageData, f32/f64 rank-3 embeddings, and cosine
assert.equal(typeof pkg.tensor, "function");
assert.equal(typeof inlineMod.tensor, "function");
const imgT = pkg.tensor({ data: clamped, width: 3, height: 2, colorSpace: "srgb" });
assert.deepEqual(imgT.shape, [2, 3, 4]);
const rgbT = imgT.sliceChannels(3);
assert.deepEqual(rgbT.shape, [2, 3, 3]);
assert.deepEqual(rgbT.reshape([6, 3]).shape, [6, 3]);
const okModel = rgbT.cluster(3, { solver: "kmeans", colorSpace: "oklab", seed: 42 });
assert.deepEqual(okModel.centroids.shape, [3, 3]);
assert.equal(okModel.assign(rgbT).length, 6);
assert.deepEqual(okModel.map(rgbT, { dither: true }).shape, [2, 3, 4]);
const backImg = okModel.map(rgbT).toImageData();
assert.equal(backImg.width, 3);
assert.equal(backImg.height, 2);
assert.equal(backImg.data.length, 24);

const emb32 = new Float32Array([
  10, 0, 0, 9, 0.2, 0,
  0, 8, 0, 0.1, 7, 0,
  0, 0, 6, 0, 0.1, 5,
  -4, 0, 0, -3, -0.1, 0,
]);
const embT = pkg.tensor(emb32, [2, 4, 3]);
assert.equal(embT.rows, 8);
const normT = embT.normalize();
assert.equal(normT.dtype, "f32");
assert.ok(Math.abs(Math.hypot(normT.data[0], normT.data[1], normT.data[2]) - 1) < 1e-6);
const cosModel = embT.cluster(4, { solver: "kmeans", metric: "cosine", seed: 7 });
assert.deepEqual(cosModel.centroids.shape, [4, 3]);
assert.equal(cosModel.assign(embT).length, 8);
assert.ok(Number.isFinite(cosModel.inertia(normT)));
const eCosModel = embT.cluster(4, { solver: "emeans", metric: "cosine", epochs: 3, seed: 7 });
assert.equal(eCosModel.it, 3);

const t64 = pkg.tensor(flat64, [4, 2]);
const m64 = t64.cluster(2, { solver: "kmeans", seed: 7 });
assert.ok(Number.isFinite(m64.inertia()));
assert.equal(t64.inertia(m64.centroids, m64.idxs), m64.inertia());
assert.throws(() => pkg.tensor(flat64, [5, 2]), (err) => err instanceof RangeError);

// 7. Explicit seed determinism without mutating Math.random
const originalRandom = Math.random;
Math.random = () => {
  throw new Error("Math.random must not be called when an explicit seed is supplied");
};
try {
  const sample = new Uint8Array(300 * 3);
  for (let i = 0; i < 300; i += 1) {
    sample[i * 3] = (i * 37) & 0xff;
    sample[i * 3 + 1] = (i * 73) & 0xff;
    sample[i * 3 + 2] = (i * 19) & 0xff;
  }
  const p1 = pkg.kmeans_rgb(sample, 8, 30, 0.1, 99);
  const p2 = pkg.kmeans_rgb(sample, 8, 30, 0.1, 99);
  assert.deepEqual(p1, p2);

  const e1 = pkg.emeans_rgb(sample, 8, 4, null, 99);
  const e2 = pkg.emeans_rgb(sample, 8, 4, null, 99);
  assert.deepEqual(e1, e2);
} finally {
  Math.random = originalRandom;
}

// 8. CSP safety: result.test works without dynamic `new Function`
const originalFunction = globalThis.Function;
globalThis.Function = function BlockedByCsp() {
  throw new EvalError("EvalError: Refused to evaluate a string as JavaScript (CSP)");
};
try {
  const vecRes = pkg.kmeans([[0, 0], [0, 1], [50, 50], [50, 51]], 2, 20, 0.001, 1);
  assert.notEqual(vecRes.test([0.2, 0.2]), vecRes.test([49.8, 49.8]));
  const eVecRes = pkg.emeans([[0, 0], [0, 1], [50, 50], [50, 51]], 2, 3, 2, 1);
  assert.notEqual(eVecRes.test([0.2, 0.2]), eVecRes.test([49.8, 49.8]));
} finally {
  globalThis.Function = originalFunction;
}

// 9. Error instances and validation
assert.throws(
  () => pkg.kmeans_rgb(new Uint8Array(6), 2, 10, Number.NaN),
  (err) => err instanceof Error && err instanceof RangeError,
);
assert.throws(
  () => pkg.kmeans([[1, 2], [3, Number.NaN]], 2, 10),
  (err) => err instanceof Error && err instanceof RangeError,
);
assert.throws(
  () => pkg.kmeans([123, [3, 4]], 2, 10),
  (err) => err instanceof Error && err instanceof TypeError,
);
assert.throws(
  () => pkg.kmeans_f64(new Float64Array([1, 2, 3]), 2, 2, 10),
  (err) => err instanceof Error && err instanceof RangeError,
);

// 10. Opt-in ./gpu subpath & automatic WASM CPU fallback
const gpuMod = await import(new URL("../pkg/gpu-node.mjs", import.meta.url).href);
assert.equal(typeof (await gpuMod.isWebGpuSupported()), "boolean");

const gpuFallbackKmeans = await gpuMod.kmeans_f32_gpu(flat32, 2, 2, {
  seed: 7,
  cpuFallbackSolver: "kmeans",
});
assert.equal(gpuFallbackKmeans.backend, "wasm-cpu");
assert.equal(gpuFallbackKmeans.k, 2);
assert.equal(gpuFallbackKmeans.dimensions, 2);
assert.ok(gpuFallbackKmeans.centroids instanceof Float32Array);
assert.equal(gpuFallbackKmeans.centroids.length, 4);
assert.ok(gpuFallbackKmeans.idxs instanceof Uint32Array);
assert.equal(gpuFallbackKmeans.idxs.length, 4);
assert.ok(gpuFallbackKmeans.counts instanceof Uint32Array);
assert.equal(gpuFallbackKmeans.counts.length, 2);
assert.ok(Number.isFinite(gpuFallbackKmeans.inertia) && gpuFallbackKmeans.inertia >= 0);

const gpuFallbackCosine = await gpuMod.kmeans_f32_gpu(cosData, 2, 2, {
  metric: "cosine",
  seed: 7,
  minWorkForGpu: 1_000_000_000,
});
assert.equal(gpuFallbackCosine.backend, "wasm-cpu");
assert.ok(gpuFallbackCosine.counts instanceof Uint32Array);
assert.ok(Number.isFinite(gpuFallbackCosine.inertia) && gpuFallbackCosine.inertia >= 0);

const gpuDs = await gpuMod.createGpuDataset(flat32, 2, { metric: "euclidean" });
const dsRes = await gpuDs.kmeans(2, { seed: 7, minWorkForGpu: 1_000_000_000 });
assert.equal(dsRes.k, 2);
assert.ok(dsRes.counts instanceof Uint32Array);
gpuDs.dispose();
await assert.rejects(() => gpuDs.kmeans(2));

const gpuFallbackEmeans = await gpuMod.kmeans_f32_gpu(flat32, 2, 2, {
  seed: 7,
  cpuFallbackSolver: "emeans",
});
assert.equal(gpuFallbackEmeans.backend, "wasm-cpu");
assert.ok(gpuFallbackEmeans.centroids instanceof Float32Array);

const gpuEmpty = await gpuMod.kmeans_f32_gpu(new Float32Array(0), 4, 2);
assert.equal(gpuEmpty.it, 0);
assert.equal(gpuEmpty.centroids.length, 0);
assert.equal(gpuEmpty.idxs.length, 0);

await assert.rejects(
  () => gpuMod.kmeans_f32_gpu([0, 0, 1, 1], 2, 2),
  (err) => err instanceof Error && err instanceof TypeError,
);
await assert.rejects(
  () => gpuMod.kmeans_f32_gpu(new Float32Array([1, 2, 3]), 0, 2),
  (err) => err instanceof Error && err instanceof RangeError,
);
await assert.rejects(
  () => gpuMod.kmeans_f32_gpu(new Float32Array([1, 2, 3]), 2, 2),
  (err) => err instanceof Error && err instanceof RangeError,
);
await assert.rejects(
  () => gpuMod.kmeans_f32_gpu(flat32, 2, 1),
  (err) => err instanceof Error && err instanceof RangeError,
);
await assert.rejects(
  () => gpuMod.kmeans_f32_gpu(new Float32Array([1, Number.NaN, 3, 4]), 2, 2),
  (err) => err instanceof Error && err instanceof RangeError,
);
await assert.rejects(
  () =>
    gpuMod.kmeans_f32_gpu(flat32, 2, 2, {
      initialCentroids: new Float32Array([0, 0]),
    }),
  (err) => err instanceof Error && err instanceof RangeError,
);

if (!(await gpuMod.isWebGpuSupported())) {
  await assert.rejects(
    () => gpuMod.kmeans_f32_gpu(flat32, 2, 2, { fallbackToCpu: false }),
    (err) => err instanceof Error && /WebGPU/i.test(err.message),
  );
}

// 11. Additional edge cases: empty helpers, invalid OKLab RGBA, cosine inertia, non-finite inertia
const emptyImg = { data: new Uint8ClampedArray(0), width: 0, height: 0, colorSpace: "srgb" };
assert.deepEqual(pkg.extractPalette(emptyImg, 3, { seed: 1 }), []);
const emptyQ = pkg.quantizeImageData(emptyImg, 3, { colorSpace: "oklab", seed: 1 });
assert.equal(emptyQ.data.length, 0);
assert.equal(emptyQ.width, 0);
assert.equal(emptyQ.height, 0);
assert.throws(
  () => pkg.quantizeImageData({ data: clamped, width: 3, height: 2 }, 3, { colorSpace: "oklab", components: 4 }),
  (err) => err instanceof RangeError,
);
assert.throws(
  () => pkg.extractPalette({ data: clamped, width: 3, height: 2 }, 3, { colorSpace: "oklab", components: 4 }),
  (err) => err instanceof RangeError,
);
assert.throws(
  () => pkg.inertia_f32(new Float32Array([Number.NaN, 0]), new Float32Array([0, 0]), new Uint32Array([0]), 2),
  (err) => err instanceof RangeError,
);
assert.throws(
  () => pkg.inertia_f64(new Float64Array([0, 0]), new Float64Array([Number.POSITIVE_INFINITY, 0]), new Uint32Array([0]), 2),
  (err) => err instanceof RangeError,
);
// Cosine model.inertia() without argument uses normalized data (matches explicit normT).
assert.ok(Math.abs(cosModel.inertia() - cosModel.inertia(normT)) < 1e-6);
// Quantize RGBA preserves alpha path and dithered OKLab works.
const qRgba = pkg.quantizeImageData({ data: clamped, width: 3, height: 2 }, 3, { components: 4, seed: 42 });
assert.equal(qRgba.data.length, 24);
const qDither = pkg.quantizeImageData({ data: clamped, width: 3, height: 2 }, 3, { colorSpace: "oklab", dither: true, seed: 42 });
assert.equal(qDither.data.length, 24);
// extractPalette accepts `solver` and `batchSize` options.
const ePal = pkg.extractPalette(clamped, 3, { solver: "emeans", batchSize: 2, epochs: 3, seed: 7 });
assert.equal(ePal.length, 3);
// Invalid tensor inputs
assert.throws(() => pkg.tensor(new Float32Array(4), [2]), (err) => err instanceof RangeError);
assert.throws(() => pkg.tensor(new Float32Array(4), [-1, 4]), (err) => err instanceof RangeError);
assert.throws(() => pkg.tensor("nope", [1, 1]), (err) => err instanceof TypeError);
assert.throws(() => embT.sliceChannels(0), (err) => err instanceof RangeError);
assert.throws(() => t64.cluster(2, { metric: "cosine" }), (err) => err instanceof TypeError);

// 12. Flagship upgrades: k-means++, initialCentroids, silhouette, autoCluster, streaming update, OKLab dither
const clusterData = new Float32Array([
  0, 0, 0.1, 0, 0, 0.1, 0.1, 0.1,
  30, 0, 30.1, 0, 30, 0.1, 30.1, 0.1,
  0, 30, 0.1, 30, 0, 30.1, 0.1, 30.1,
]);
const ct = pkg.tensor(clusterData, [12, 2]);
const ppSeeds = ct.initCentroids(3, { seed: 42 });
assert.deepEqual(ppSeeds.shape, [3, 2]);
assert.equal(ppSeeds.dtype, "f32");
assert.deepEqual(pkg.kmeans_pp_f32(clusterData, 2, 3, 42), ppSeeds.data);
const pp64 = pkg.tensor(Float64Array.from(clusterData), [12, 2]).initCentroids(3, { seed: 42 });
assert.deepEqual(pp64.shape, [3, 2]);
assert.equal(pp64.dtype, "f64");

const warmM = ct.cluster(3, { init: "kmeans++", seed: 42 });
assert.ok(warmM.inertia() < 1.0);
const explicitM = ct.cluster(3, { initialCentroids: ppSeeds });
assert.deepEqual(explicitM.idxs, warmM.idxs);
const sil = ct.silhouette(warmM.idxs, { maxSamples: 0 });
assert.ok(sil > 0.99);
assert.ok(Math.abs(pkg.silhouette_f64(Float64Array.from(clusterData), warmM.idxs, 2, 0, null) - sil) < 1e-6);

const autoSil = ct.autoCluster({ kMin: 2, kMax: 5, criterion: "silhouette", init: "kmeans++", seed: 42 });
assert.equal(autoSil.bestK, 3);
assert.equal(autoSil.scores.length, 4);
const autoElbow = ct.autoCluster({ kMin: 2, kMax: 5, criterion: "elbow", init: "kmeans++", seed: 42 });
assert.equal(autoElbow.bestK, 3);

// Streaming mini-batch update()
const streamed = warmM.update(new Float32Array([1, 0, 31, 0, 1, 30]), { alpha: 0.5 });
assert.equal(streamed.it, warmM.it + 1);
assert.equal(streamed.counts.length, 3);
assert.equal(streamed.idxs.length, 3);
assert.ok(Number.isFinite(streamed.inertia()));
const stepDirect = pkg.emeans_step_f32(clusterData, ppSeeds.data, new Float64Array([1, 1, 1]), 2, 0.25);
assert.equal(stepDirect.centroids.length, 6);

// Perceptual OKLab Floyd-Steinberg dithering via WASM and Tensor.map
const okDither = pkg.apply_palette_dithered_oklab(clamped.slice(0, 18), 3, 2, rgbaPalette.slice(0, 9), 3);
assert.equal(okDither.length, 24);
const qOklabDither = rgbT.map(okModel.centroids, { colorSpace: "oklab", dither: true });
assert.deepEqual(qOklabDither.shape, [2, 3, 4]);

// Validation guards on new helpers
assert.throws(() => ct.initCentroids(3, { method: "bad" }), (err) => err instanceof RangeError);
assert.throws(() => ct.cluster(3, { init: "bad" }), (err) => err instanceof RangeError);
assert.throws(() => ct.autoCluster({ kMin: 1, kMax: 3 }), (err) => err instanceof RangeError);
assert.throws(() => ct.autoCluster({ criterion: "bad" }), (err) => err instanceof RangeError);
assert.throws(() => cosModel.update(new Float32Array([1, 0, 0])), (err) => err instanceof TypeError);

// 13. Optimal 1D mono-tensor clustering (Monge DP)
const monoData = new Float64Array([0, 0.1, 0.2, 10, 10.1, 10.2, 50, 50.1, 50.2]);
const optRes = pkg.kmeans_1d_optimal(monoData, 3);
assert.equal(optRes.k, 3);
assert.equal(optRes.dimensions, 1);
assert.equal(optRes.centroids.length, 3);
const monoT = pkg.tensor(monoData, [9, 1]);
const optModel = monoT.cluster(3, { optimal: true });
assert.deepEqual(optModel.centroids.shape, [3, 1]);
assert.ok(optModel.inertia() < 0.1);
assert.throws(() => ct.cluster(3, { optimal: true }), (err) => err instanceof RangeError);

// 14. Higher-order ND Pythagorean-subspace HamerlyOperator & composable Tensor.operator()
const rawOp = new pkg.HamerlyOperator(Float64Array.from(clusterData), 2, 2);
assert.equal(rawOp.rows, 12);
assert.equal(rawOp.dims, 2);
assert.equal(rawOp.rank, 2);
const clusterData64 = Float64Array.from(clusterData);
const rawOpRes = rawOp.apply(3, 20, 0, 42, Float64Array.from(ppSeeds.data));
assert.equal(rawOpRes.centroids.length, 6);
assert.deepEqual(rawOp.assign(rawOpRes.centroids), rawOpRes.idxs);
const rawInertia = rawOp.inertia(rawOpRes.centroids);
assert.ok(rawInertia < 1.0);
assert.ok(Math.abs(rawInertia - pkg.inertia_f64(clusterData64, rawOpRes.centroids, rawOpRes.idxs, 2)) < 1e-10);
const rawForgyRes = rawOp.apply(3, 20, 0, 42, null);
assert.equal(rawForgyRes.centroids.length, 6);
assert.ok(Number.isFinite(rawOp.inertia(rawForgyRes.centroids)));
rawOp.free();

const tOp = ct.operator({ rank: 2 });
assert.equal(tOp.rows, 12);
assert.equal(tOp.rank, 2);
const opModel = tOp.apply(3, { init: "kmeans++", seed: 42 });
assert.deepEqual(opModel.centroids.shape, [3, 2]);
assert.ok(tOp.inertia(opModel.centroids) < 1.0);
assert.deepEqual(tOp.assign(opModel.centroids), opModel.idxs);
const opAuto = tOp.autoCluster({ kMin: 2, kMax: 5, criterion: "elbow", init: "kmeans++", seed: 42 });
assert.equal(opAuto.bestK, 3);
tOp.dispose();
// High-D subspace projection check (D=32, rank=4)
const hiD = new Float64Array(24 * 32);
for (let i = 0; i < 24; i += 1) {
  const c = i % 3;
  hiD[i * 32 + c] = 25 * (c + 1);
  hiD[i * 32 + 3] = (i % 8) * 0.1;
}
const hiOp = pkg.tensor(hiD, [24, 32]).operator({ rank: 4 });
assert.equal(hiOp.rank, 4);
const hiRes = hiOp.apply(3, { init: "kmeans++", seed: 7 });
assert.deepEqual(hiOp.assign(hiRes.centroids), hiRes.idxs);
assert.ok(Math.abs(hiOp.inertia(hiRes.centroids) - hiRes.inertia()) < 1e-10);
hiOp.dispose();
assert.throws(() => tOp.apply(3), (err) => err instanceof Error);
assert.throws(() => rgbT.operator(), (err) => err instanceof TypeError);

console.log("package smoke tests passed");
