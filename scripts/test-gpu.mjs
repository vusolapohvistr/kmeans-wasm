#!/usr/bin/env node

import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { extname, resolve } from "node:path";
import { chromium } from "playwright";

const ROOT = resolve(import.meta.dirname, "..");
const MIME = {
  ".html": "text/html",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".wasm": "application/wasm",
  ".css": "text/css",
};

const BLANK_HTML = "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>gpu-test</title></head><body></body></html>";

const defaultLibs = resolve(ROOT, ".browsers/libs/usr/lib/x86_64-linux-gnu");
const libs = process.env.BROWSER_LIBS ?? (existsSync(defaultLibs) ? defaultLibs : null);
if (libs && process.platform === "linux") {
  process.env.LD_LIBRARY_PATH = [libs, process.env.LD_LIBRARY_PATH].filter(Boolean).join(":");
}

const server = createServer(async (req, res) => {
  const pathPart = decodeURIComponent((req.url ?? "/").split("?")[0]);
  if (pathPart === "/" || pathPart === "/gpu-test.html") {
    res.writeHead(200, { "content-type": "text/html" });
    res.end(BLANK_HTML);
    return;
  }
  const target = resolve(ROOT, "." + pathPart);
  if (!target.startsWith(ROOT)) {
    res.writeHead(403).end("forbidden");
    return;
  }
  try {
    const body = await readFile(target);
    res.writeHead(200, { "content-type": MIME[extname(target)] ?? "application/octet-stream" });
    res.end(body);
  } catch {
    res.writeHead(404).end("not found");
  }
});

await new Promise((r) => server.listen(0, "127.0.0.1", r));
const port = server.address().port;
const base = `http://127.0.0.1:${port}`;

const browser = await chromium.launch({
  args: ["--enable-unsafe-webgpu", "--enable-unsafe-swiftshader"],
  env: { ...process.env },
});

try {
  const page = await browser.newPage();
  const pageErrors = [];
  const consoleErrors = [];
  page.on("pageerror", (e) => pageErrors.push(e.message));
  page.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push(msg.text());
  });

  await page.goto(`${base}/gpu-test.html`);

  const report = await page.evaluate(async () => {
    const cpu = await import("/pkg/browser.mjs");
    const gpu = await import("/pkg/gpu-browser.mjs");

    const supported = await gpu.isWebGpuSupported();
    if (!supported) {
      return { supported: false };
    }

    const device = await gpu.getGpuDevice();
    if (!device) {
      return { supported: false };
    }
    const supportedWhileCached = await gpu.isWebGpuSupported();
    const adapter = await navigator.gpu.requestAdapter();
    const adapterInfo = adapter?.info
      ? {
          vendor: adapter.info.vendor ?? "",
          architecture: adapter.info.architecture ?? "",
          description: adapter.info.description ?? "",
        }
      : {};

    function makeData(n, d, seed = 1337) {
      let s = seed >>> 0;
      const out = new Float32Array(n * d);
      for (let i = 0; i < out.length; i += 1) {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        out[i] = ((s >>> 8) / 16777216) * 2 - 1;
      }
      return out;
    }

    function mseOf(data, centroids, idxs, n, d) {
      let sum = 0;
      for (let i = 0; i < n; i += 1) {
        const c = idxs[i];
        const po = i * d;
        const co = c * d;
        for (let j = 0; j < d; j += 1) {
          const diff = data[po + j] - centroids[co + j];
          sum += diff * diff;
        }
      }
      return sum / n;
    }

    // 1. Separated 3D clusters
    const sep = new Float32Array(500 * 3);
    const centers = [
      [0, 0, 0],
      [20, 0, 0],
      [0, 20, 0],
      [0, 0, 20],
    ];
    for (let i = 0; i < 500; i += 1) {
      const c = centers[i % 4];
      sep[i * 3] = c[0] + ((i % 7) - 3) * 0.05;
      sep[i * 3 + 1] = c[1] + ((i % 5) - 2) * 0.05;
      sep[i * 3 + 2] = c[2] + ((i % 3) - 1) * 0.05;
    }
    const sepInit = new Float32Array([0, 0, 0, 20, 0, 0, 0, 20, 0, 0, 0, 20]);
    const sepGpu = await gpu.kmeans_f32_gpu(sep, 3, 4, {
      maxIter: 20,
      convergenceThreshold: 1e-6,
      checkEvery: 1,
      initialCentroids: sepInit,
      fallbackToCpu: false,
    });
    const sepMse = mseOf(sep, sepGpu.centroids, sepGpu.idxs, 500, 3);
    const sepCountSum = sepGpu.counts.reduce((a, b) => a + b, 0);

    // 2. Non-power-of-two, K > K_TILE(32), D = 1, negative coords, and N = 1
    const shapes = [
      { n: 1000, d: 17, k: 11, iters: 15 },
      { n: 2048, d: 128, k: 32, iters: 10 },
      { n: 1024, d: 384, k: 16, iters: 8 },
      { n: 512, d: 1, k: 33, iters: 8 },
      { n: 1, d: 7, k: 3, iters: 4 },
    ];
    const shapeChecks = [];
    for (const s of shapes) {
      const pts = makeData(s.n, s.d, 42 + s.d + s.k);
      const cpuRes = cpu.kmeans_f32(pts, s.d, s.k, s.iters, 0, 42);
      const gpuRes = await gpu.kmeans_f32_gpu(pts, s.d, s.k, {
        maxIter: s.iters,
        convergenceThreshold: 0,
        seed: 42,
        fallbackToCpu: false,
      });
      const cpuFinalIdxs = cpu.assign_f32(pts, cpuRes.centroids, s.d);
      const cpuMse = mseOf(pts, cpuRes.centroids, cpuFinalIdxs, s.n, s.d);
      const gpuMse = mseOf(pts, gpuRes.centroids, gpuRes.idxs, s.n, s.d);
      const countSum = gpuRes.counts.reduce((a, b) => a + b, 0);
      shapeChecks.push({
        ...s,
        backend: gpuRes.backend,
        it: gpuRes.it,
        cpuMse,
        gpuMse,
        gpuInertia: gpuRes.inertia,
        relDiff: cpuMse === 0 ? Math.abs(gpuMse) : Math.abs(gpuMse - cpuMse) / cpuMse,
        countSum,
        allFinite: gpuRes.centroids.every(Number.isFinite) && Number.isFinite(gpuRes.inertia),
      });
    }

    // 3. Cosine metric mode (spherical k-means)
    const cosPts = new Float32Array(256 * 16);
    for (let i = 0; i < 256; i += 1) {
      const base = i * 16;
      const g = i % 4;
      cosPts[base + g] = 10 + (i % 3) * 0.2;
      cosPts[base + ((g + 4) % 16)] = ((i % 7) - 3) * 0.05;
    }
    const cosRes = await gpu.kmeans_f32_gpu(cosPts, 16, 4, {
      metric: "cosine",
      maxIter: 20,
      convergenceThreshold: 1e-5,
      checkEvery: 2,
      seed: 123,
      fallbackToCpu: false,
    });
    const cosNormsOk = (() => {
      for (let c = 0; c < 4; c += 1) {
        let sq = 0;
        for (let d = 0; d < 16; d += 1) {
          const v = cosRes.centroids[c * 16 + d];
          sq += v * v;
        }
        if (Math.abs(Math.sqrt(sq) - 1) > 1e-3 && sq !== 0) return false;
      }
      return true;
    })();

    // 4. Persistent createGpuDataset API
    const dsData = makeData(1024, 32, 88);
    const dataset = await gpu.createGpuDataset(dsData, 32, { metric: "euclidean" });
    const dsOnGpu = dataset.onGpu;
    const dsK4 = await dataset.kmeans(4, { maxIter: 8, convergenceThreshold: 0, seed: 7, fallbackToCpu: false });
    const dsK8 = await dataset.kmeans(8, { maxIter: 8, convergenceThreshold: 0, seed: 7, fallbackToCpu: false });
    dataset.dispose();
    let disposedThrew = false;
    try {
      await dataset.kmeans(4);
    } catch {
      disposedThrew = true;
    }

    // 5. minWorkForGpu automatic CPU fallback
    const smallFallback = await gpu.kmeans_f32_gpu(sep, 3, 4, {
      maxIter: 10,
      seed: 42,
      minWorkForGpu: 1_000_000_000,
    });

    // 6. Option validation errors
    const validationErrors = [];
    for (const [label, fn] of [
      ["bad metric", () => gpu.kmeans_f32_gpu(sep, 3, 4, { metric: "manhattan" })],
      ["bad solver", () => gpu.kmeans_f32_gpu(sep, 3, 4, { cpuFallbackSolver: "dbscan" })],
      ["bad seed", () => gpu.kmeans_f32_gpu(sep, 3, 4, { seed: Number.NaN })],
      ["bad minWorkForGpu", () => gpu.kmeans_f32_gpu(sep, 3, 4, { minWorkForGpu: -1 })],
    ]) {
      try {
        await fn();
      } catch (err) {
        validationErrors.push({ label, isRangeError: err instanceof RangeError });
      }
    }

    // 7. Degenerate k > N (empty clusters remain finite, zero NaNs)
    const tiny = new Float32Array([1, 2, 3, 4, 5, 6]);
    const degRes = await gpu.kmeans_f32_gpu(tiny, 3, 5, {
      maxIter: 5,
      convergenceThreshold: 0,
      seed: 9,
      fallbackToCpu: false,
    });

    // 8. Deterministic seed without Math.random + skipValidation
    const origRandom = Math.random;
    Math.random = () => {
      throw new Error("Math.random called unexpectedly");
    };
    let detMatch = false;
    try {
      const dPts = makeData(512, 32, 99);
      const a = await gpu.kmeans_f32_gpu(dPts, 32, 8, {
        maxIter: 10,
        convergenceThreshold: 0,
        seed: 42,
        skipValidation: true,
        fallbackToCpu: false,
      });
      const b = await gpu.kmeans_f32_gpu(dPts, 32, 8, {
        maxIter: 10,
        convergenceThreshold: 0,
        seed: 42,
        fallbackToCpu: false,
      });
      detMatch =
        a.centroids.length === b.centroids.length &&
        a.centroids.every((v, i) => v === b.centroids[i]) &&
        a.idxs.every((v, i) => v === b.idxs[i]) &&
        a.counts.every((v, i) => v === b.counts[i]);
    } finally {
      Math.random = origRandom;
    }

    // 9. Early convergence vs fixed maxIter (check idxs/counts/inertia match final centroids)
    const earlyRes = await gpu.kmeans_f32_gpu(sep, 3, 4, {
      maxIter: 50,
      convergenceThreshold: 1e-4,
      checkEvery: 1,
      initialCentroids: sepInit,
      fallbackToCpu: false,
    });
    const oneIterRes = await gpu.kmeans_f32_gpu(makeData(512, 8, 321), 8, 6, {
      maxIter: 1,
      convergenceThreshold: 0,
      seed: 19,
      fallbackToCpu: false,
    });
    const oneIterData = makeData(512, 8, 321);
    const oneIterMse = mseOf(oneIterData, oneIterRes.centroids, oneIterRes.idxs, 512, 8);
    const oneIterInertiaMatches = Math.abs(oneIterRes.inertia / 512 - oneIterMse) < 0.01;
    const oneIterCountsMatch = (() => {
      const recount = new Uint32Array(6);
      for (let i = 0; i < oneIterRes.idxs.length; i += 1) recount[oneIterRes.idxs[i]] += 1;
      return recount.every((v, i) => v === oneIterRes.counts[i]);
    })();

    // 9b. Shifted cloud (1e5 + [-1..1]) verifies dotSafe = 0 cancellation-free fallback
    const shiftedBase = makeData(256, 16, 555);
    const shiftedPts = new Float32Array(shiftedBase.length);
    for (let i = 0; i < shiftedBase.length; i += 1) shiftedPts[i] = 1e5 + shiftedBase[i];
    const shiftedCpu = cpu.kmeans_f32(shiftedPts, 16, 4, 8, 0, 42);
    const shiftedGpu = await gpu.kmeans_f32_gpu(shiftedPts, 16, 4, {
      maxIter: 8,
      convergenceThreshold: 0,
      seed: 42,
      fallbackToCpu: false,
    });
    const shiftedCpuIdxs = cpu.assign_f32(shiftedPts, shiftedCpu.centroids, 16);
    const shiftedCpuMse = mseOf(shiftedPts, shiftedCpu.centroids, shiftedCpuIdxs, 256, 16);
    const shiftedGpuMse = mseOf(shiftedPts, shiftedGpu.centroids, shiftedGpu.idxs, 256, 16);
    const shiftedCheck = {
      backend: shiftedGpu.backend,
      allFinite: shiftedGpu.centroids.every(Number.isFinite) && Number.isFinite(shiftedGpu.inertia),
      relDiff: shiftedCpuMse === 0 ? Math.abs(shiftedGpuMse) : Math.abs(shiftedGpuMse - shiftedCpuMse) / shiftedCpuMse,
      countSum: shiftedGpu.counts.reduce((a, b) => a + b, 0),
    };

    // 10. Benchmark sample (GPU vs WASM CPU)
    const benchmarks = [];
    for (const cfg of [{ n: 10_000, d: 128, k: 32, iters: 10 }]) {
      const pts = makeData(cfg.n, cfg.d, 777);
      await gpu.kmeans_f32_gpu(pts, cfg.d, cfg.k, {
        maxIter: 2,
        convergenceThreshold: 0,
        seed: 42,
        fallbackToCpu: false,
      });
      const tGpu0 = performance.now();
      const gpuOut = await gpu.kmeans_f32_gpu(pts, cfg.d, cfg.k, {
        maxIter: cfg.iters,
        convergenceThreshold: 0,
        seed: 42,
        fallbackToCpu: false,
      });
      const gpuMs = performance.now() - tGpu0;

      const tCpuK0 = performance.now();
      const cpuKOut = cpu.kmeans_f32(pts, cfg.d, cfg.k, cfg.iters, 0, 42);
      const cpuKMs = performance.now() - tCpuK0;

      const tCpuE0 = performance.now();
      const cpuEOut = cpu.emeans_f32(pts, cfg.d, cfg.k, 5, null, 42);
      const cpuEMs = performance.now() - tCpuE0;

      benchmarks.push({
        ...cfg,
        gpuMs: Number(gpuMs.toFixed(1)),
        cpuKmeansMs: Number(cpuKMs.toFixed(1)),
        cpuEmeans5EpMs: Number(cpuEMs.toFixed(1)),
        gpuVsKmeans: `${(cpuKMs / gpuMs).toFixed(1)}x`,
        gpuMse: Number(mseOf(pts, gpuOut.centroids, gpuOut.idxs, cfg.n, cfg.d).toFixed(4)),
        gpuInertiaPerPt: Number((gpuOut.inertia / cfg.n).toFixed(4)),
        cpuKMse: Number(mseOf(pts, cpuKOut.centroids, cpuKOut.idxs, cfg.n, cfg.d).toFixed(4)),
        cpuEMse: Number(mseOf(pts, cpuEOut.centroids, cpuEOut.idxs, cfg.n, cfg.d).toFixed(4)),
      });
    }

    gpu.releaseGpuDevice();

    return {
      supported: true,
      supportedWhileCached,
      adapterInfo,
      sepBackend: sepGpu.backend,
      sepMse,
      sepInertia: sepGpu.inertia,
      sepCountSum,
      shapeChecks,
      cosBackend: cosRes.backend,
      cosNormsOk,
      cosInertiaFinite: Number.isFinite(cosRes.inertia),
      cosCountSum: cosRes.counts.reduce((a, b) => a + b, 0),
      dsOnGpu,
      dsK4Backend: dsK4.backend,
      dsK8InertiaLowerOrFinite: Number.isFinite(dsK8.inertia) && dsK8.inertia <= dsK4.inertia * 1.05,
      disposedThrew,
      smallFallbackBackend: smallFallback.backend,
      smallFallbackHasInertia: Number.isFinite(smallFallback.inertia),
      validationErrors,
      degFinite: degRes.centroids.every(Number.isFinite) && degRes.centroids.length === 15,
      detMatch,
      earlyIters: earlyRes.it,
      oneIterInertiaMatches,
      oneIterCountsMatch,
      shiftedCheck,
      benchmarks,
    };
  });

  assert.deepEqual(pageErrors, [], `unexpected page errors: ${pageErrors.join("; ")}`);
  assert.deepEqual(consoleErrors, [], `unexpected console errors: ${consoleErrors.join("; ")}`);
  assert.equal(report.supported, true, "WebGPU must be supported in headless GPU check");
  assert.equal(report.supportedWhileCached, true);
  assert.equal(report.sepBackend, "webgpu");
  assert.equal(report.sepCountSum, 500);
  assert.ok(report.sepMse < 0.05, `expected near-zero separated MSE, got ${report.sepMse}`);
  assert.ok(Math.abs(report.sepInertia / 500 - report.sepMse) < 0.01, "inertia/n should match MSE");
  for (const s of report.shapeChecks) {
    assert.equal(s.backend, "webgpu");
    assert.equal(s.it, s.iters);
    assert.equal(s.countSum, s.n);
    assert.ok(s.allFinite, `non-finite centroids/inertia on ${s.n}x${s.d}`);
    assert.ok(
      s.relDiff < 0.01,
      `MSE diverged too far on ${s.n}x${s.d} k=${s.k}: relDiff=${s.relDiff} cpuMse=${s.cpuMse} gpuMse=${s.gpuMse} gpuInertia/n=${s.gpuInertia / s.n}`,
    );
  }
  assert.equal(report.cosBackend, "webgpu");
  assert.equal(report.cosNormsOk, true, "cosine centroids should be unit normalized");
  assert.equal(report.cosInertiaFinite, true);
  assert.equal(report.cosCountSum, 256);
  assert.equal(report.dsOnGpu, true);
  assert.equal(report.dsK4Backend, "webgpu");
  assert.equal(report.dsK8InertiaLowerOrFinite, true);
  assert.equal(report.disposedThrew, true);
  assert.equal(report.smallFallbackBackend, "wasm-cpu");
  assert.equal(report.smallFallbackHasInertia, true);
  assert.equal(report.validationErrors.length, 4);
  for (const v of report.validationErrors) {
    assert.equal(v.isRangeError, true, `${v.label} should throw RangeError`);
  }
  assert.equal(report.degFinite, true, "degenerate k > N produced non-finite centroids");
  assert.equal(report.detMatch, true, "seed determinism failed");
  assert.ok(report.earlyIters < 50, `early convergence did not stop: ${report.earlyIters}`);
  assert.equal(report.oneIterInertiaMatches, true, "1-iter inertia did not match final centroids");
  assert.equal(report.oneIterCountsMatch, true, "1-iter counts did not match final idxs");
  assert.equal(report.shiftedCheck.backend, "webgpu");
  assert.equal(report.shiftedCheck.allFinite, true, "shifted cloud produced non-finite values");
  assert.equal(report.shiftedCheck.countSum, 256);
  assert.ok(
    report.shiftedCheck.relDiff < 0.01,
    `shifted cloud MSE diverged: relDiff=${report.shiftedCheck.relDiff}`,
  );

  console.log("WebGPU tests passed:", JSON.stringify(report, null, 2));
} finally {
  await browser.close();
  server.close();
}
