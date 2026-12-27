# kmeans-wasm

Fast, deterministic **k-means** (Hamerly) and stochastic **e-means** clustering in Rust compiled to WebAssembly (`simd128`), with zero-config ESM support for Node.js, Vite, Webpack, Next.js, and browsers.

[![npm version](https://img.shields.io/npm/v/kmeans-wasm.svg)](https://www.npmjs.com/package/kmeans-wasm)
[![CI](https://github.com/vusolapohvistr/kmeans-wasm/actions/workflows/ci.yml/badge.svg)](https://github.com/vusolapohvistr/kmeans-wasm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE_MIT)

- **Try it live:** [Interactive browser playground](https://vusolapohvistr.github.io/kmeans-wasm/) (upload any image, adjust palette size, toggle Floyd–Steinberg dithering, copy hex swatches)
- **Zero-config runtime support:** works out of the box in Node.js (ESM & `require`), Vite, Webpack, Next.js, and browsers—plus `./inline` (`init()` & `initSync()`, zero fetch/bundler config) and `./web` (explicit `init`)
- **Zero `eval` / CSP-safe:** works under strict Content Security Policies (Chrome Manifest V3, Electron, hardened SSR)
- **TypeScript-first:** full `.d.ts` declarations accepting both `Uint8Array` and `Uint8ClampedArray` (`ImageData.data`) directly
- **Perceptual color & embeddings:** OKLab color quantization (`kmeans_oklab`, `emeans_oklab`, `apply_palette_oklab`), spherical cosine k-means (`kmeans_cosine_f32`, `emeans_cosine_f32`), batch assignment/inertia (`assign_*`, `inertia_*`), and ergonomic `extractPalette` / `quantizeImageData` helpers

## Quick start

```js
import { kmeans_rgba, apply_palette } from "kmeans-wasm";

const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
const palette = kmeans_rgba(imageData.data, 16, 30, 0.1, 42); // deterministic seed 42
const quantized = apply_palette(imageData.data, palette, 4);
```

## Installation

```sh
npm install kmeans-wasm
```

### Environments & bundlers

| Import path | Initialization | Best for |
| --- | --- | --- |
| `"kmeans-wasm"` | Automatic (Node `fs` or browser `fetch` + top-level `await`) | Node.js 20+, Vite, Webpack 5, Next.js, modern ESM browsers |
| `"kmeans-wasm/inline"` | Call `await init()` or `initSync()` once (WASM embedded as base64, no `.wasm` asset fetch) | Environments without `.wasm` asset bundling or top-level `await` |
| `"kmeans-wasm/web"` | Call `await init(urlOrBytes)` explicitly | Custom WASM hosting, CDNs, or manual caching |
| `"kmeans-wasm/gpu"` | Async tiled WebGPU (`kmeans_f32_gpu`, `createGpuDataset`) with automatic WASM fallback | Large high-dimensional `Float32Array` embeddings (`D >= 64`) |

```js
// Zero-asset / zero-bundler-plugin usage (e.g. legacy bundlers or inline workers):
import init, { initSync, kmeans_rgb } from "kmeans-wasm/inline";
await init(); // or initSync();
```

**Bundler tips:**
- **Vite:** If pre-bundling complains about top-level `await` or `.wasm` URLs, add `optimizeDeps: { exclude: ["kmeans-wasm"] }` in `vite.config.ts` (or import `"kmeans-wasm/inline"`).
- **Next.js (App Router / Server Components):** Use `"kmeans-wasm"` in Node routes/server actions or import `"kmeans-wasm/inline"` inside `"use client"` components/workers if your Webpack/Turbopack config does not emit `.wasm` assets.
- **Web Workers:** Both `"kmeans-wasm"` and `"kmeans-wasm/inline"` (`initSync()`) run cleanly off the main thread in dedicated workers.

## Requirements

Uses WebAssembly SIMD (`simd128`), bulk memory, reference types, sign extension, non-trapping float-to-int conversion, and multi-value: Chrome 91+, Firefox 89+, Safari 16.4+, or Node.js 20+.

## Features

- **Exact Hamerly k-means** (`kmeans*`), bit-for-bit stable for a given seed
- **e-means mini-batch EMA** (`emeans*`), reaching comparable palettes in ~5 passes (~8.3× faster on photographs)
- **Distinct-color reduction** for packed RGB/RGBA buffers (Celebi weighted sort-means), speeding up real images by 5×–50× with bit-identical results
- **Palette mapping & dithering** (`apply_palette`, `apply_palette_indices`, `apply_palette_dithered` with Floyd–Steinberg error diffusion)
- **Flat TypedArray vector clustering** (`kmeans_f64`, `kmeans_f32`, `emeans_f64`, `emeans_f32`) avoiding JS nested-array marshaling overhead
- **Explicit deterministic `seed`** on every clustering entry point (no global `Math.random` patching needed)

## API overview

| Export | Input | Returns | Use it for |
| --- | --- | --- | --- |
| `kmeans_rgb` | `Uint8Array \| Uint8ClampedArray` (3/px) | `Uint8Array` | RGB image & palette work |
| `kmeans_rgba` | `Uint8Array \| Uint8ClampedArray` (4/px) | `Uint8Array` | `ImageData.data` directly (clusters alpha too) |
| `kmeans_oklab` / `emeans_oklab` | `Uint8Array \| Uint8ClampedArray` (3/px) | `Uint8Array` | Perceptually uniform OKLab color quantization |
| `kmeans_f64` / `kmeans_f32` | `Float64Array` / `Float32Array` + `dimensions` | `{ k, it, dimensions, centroids, idxs }` | Fast vector/embedding clustering without nested arrays |
| `kmeans_cosine_f32` / `emeans_cosine_f32` | `Float32Array` + `dimensions` | `{ k, it, dimensions, centroids, idxs }` | Spherical / cosine clustering (L2-normalizes rows & centroids) |
| `assign_f32` / `assign_f64` | `data`, `centroids`, `dimensions` | `Uint32Array` | Batch nearest-centroid assignment using SIMD kernels |
| `inertia_f32` / `inertia_f64` | `data`, `centroids`, `idxs`, `dimensions` | `number` | Exact WCSS / inertia computed in `f64` |
| `kmeans_f32_gpu` (`"kmeans-wasm/gpu"`) | `Float32Array` + `dimensions` | `Promise<{ k, it, dimensions, centroids, idxs, counts, inertia, backend }>` | Async WebGPU clustering (Euclidean or cosine) with CPU fallback |
| `createGpuDataset` (`"kmeans-wasm/gpu"`) | `Float32Array` + `dimensions` | `Promise<IGpuDataset>` | Upload vectors once to GPU for repeated `k`-sweeps |
| `extractPalette` | `ImageData \| ByteBuffer`, `k`, `options?` | `IPaletteEntry[]` | Dominance-sorted palette with `{ r, g, b, a, hex, count, share }` |
| `quantizeImageData` | `ImageData`, `k`, `options?` | `ImageData` | One-call sRGB/OKLab quantization with optional dithering |
| `tensor` | `ImageData \| TypedArray + shape` | `Tensor` | Composable view with `.reshape()`, `.sliceChannels()`, `.normalize()`, `.cluster()`, `.assign()`, `.inertia()`, `.map()`, `.toImageData()` |
| `kmeans` | `Array<Array<number>>` | `{ k, it, centroids, idxs, test }` | Convenience API for nested JS arrays |
| `emeans_rgb` / `emeans_rgba` | `Uint8Array \| Uint8ClampedArray` | `Uint8Array` | Comparable palette in a fixed pass budget |
| `emeans_f64` / `emeans_f32` | `Float64Array` / `Float32Array` + `dimensions` | `{ k, it, dimensions, centroids, idxs }` | Fast stochastic clustering over flat typed vectors |
| `emeans` | `Array<Array<number>>` | `{ k, it, centroids, idxs, test }` | Stochastic clustering for nested JS arrays |
| `apply_palette` | `pixels`, `palette`, `components` (3 \| 4) | `Uint8Array` (RGBA) | Quantized pixels ready for `ImageData` |
| `apply_palette_oklab` | `pixels`, `palette`, `components` (3 \| 4) | `Uint8Array` (RGBA) | Perceptual nearest-palette mapping in OKLab space |
| `apply_palette_indices` | `pixels`, `palette`, `components` (3 \| 4) | `Uint32Array` | Palette index per pixel (GIF/PNG-8/WebGL) |
| `apply_palette_dithered` | `pixels`, `width`, `height`, `palette`, `components` | `Uint8Array` (RGBA) | Floyd–Steinberg dithered quantization |

### Flat vector clustering (`Float64Array` / `Float32Array`)

```ts
import { kmeans_f32, emeans_f64 } from "kmeans-wasm";

// 4 vectors of 3 dimensions each, packed row-major
const vectors = new Float32Array([
  0, 0, 0,
  0.1, 0.2, 0.1,
  10, 10, 10,
  10.2, 9.9, 10.1,
]);

const result = kmeans_f32(vectors, 3, 2, 100, 1e-4, 42);
// result.centroids -> Float32Array(6), result.idxs -> Uint32Array(4)

const fast = emeans_f64(new Float64Array(vectors), 3, 2, 5, null, 42);
```

### WebGPU acceleration (`"kmeans-wasm/gpu"`)

For large, high-dimensional `Float32Array` datasets (such as embedding vectors where distance concentration defeats Hamerly bounds on CPU), `"kmeans-wasm/gpu"` provides an opt-in async tiled WGSL solver with zero extra WASM bundle size and automatic CPU fallback:

```ts
import { createGpuDataset, kmeans_f32_gpu } from "kmeans-wasm/gpu";

const result = await kmeans_f32_gpu(embeddingsF32, 384, 64, {
  metric: "cosine", // or "euclidean" (default)
  maxIter: 25,
  convergenceThreshold: 1e-4,
  seed: 42,
});
// result.backend is "webgpu" (or "wasm-cpu" when falling back automatically)
// result.counts -> Uint32Array(64), result.inertia -> number

// Upload once for repeated k-sweeps / elbow plots:
const dataset = await createGpuDataset(embeddingsF32, 384, { metric: "cosine" });
try {
  const k16 = await dataset.kmeans(16, { seed: 42 });
  const k32 = await dataset.kmeans(32, { seed: 42 });
} finally {
  dataset.dispose();
}
```

- When WebGPU is unavailable or `pointCount * dimensions * k < 50_000_000` (configurable via `minWorkForGpu` or `fallbackToCpu: false`), it transparently falls back to WebAssembly CPU (`kmeans_f32`/`emeans_f32`, or `kmeans_cosine_f32`/`emeans_cosine_f32` when `metric: "cosine"`).
- `inertia` reports total squared Euclidean distance in `"euclidean"` mode, and total cosine distance `sum(1 - cos(theta))` in `"cosine"` mode.
- The first call caches and reuses the `GPUDevice` and compiled pipelines; call `releaseGpuDevice()` to free it explicitly or pass your own `{ device }`.
- Pass `skipValidation: true` if you already verified the `Float32Array` contains only finite numbers.

### Nested array vector spaces

```js
import { kmeans } from "kmeans-wasm";

const data = [
  [1, 2],
  [2, 3],
  [3, 4],
  [4, 5],
];

const result = kmeans(data, 3, 1_000, 0.001, 42);

console.log(result.centroids); // number[][]
console.log(result.idxs);      // Uint32Array

// Assign a new point (or pass a custom distance callback)
const cluster = result.test([2.5, 3.5]);
const byManhattan = result.test([2.5, 3.5], (a, b) =>
  a.reduce((sum, value, i) => sum + Math.abs(value - b[i]), 0),
);
```

### Quantizing & dithering an image in the browser

```js
import { kmeans_rgba, apply_palette, apply_palette_dithered } from "kmeans-wasm";

const context = canvas.getContext("2d", { willReadFrequently: true });
const image = context.getImageData(0, 0, canvas.width, canvas.height);

// Uint8ClampedArray (image.data) is accepted directly
const palette = kmeans_rgba(image.data, 16, 30, 0.1, 42);

// Exact nearest-palette mapping:
const flat = apply_palette(image.data, palette, 4);
// Or Floyd-Steinberg error-diffusion dithering:
const dithered = apply_palette_dithered(image.data, canvas.width, canvas.height, palette, 4);

const output = context.createImageData(canvas.width, canvas.height);
output.data.set(dithered);
context.putImageData(output, 0, 0);
```

`apply_palette` and `apply_palette_indices` resolve each distinct color once and map pixels with a table probe. Ties go to the lower palette index, matching the clustering core. Pass `3` with `kmeans_rgb` and `apply_palette` / `apply_palette_dithered` writes an opaque alpha (`255`).

### e-means: a pass budget instead of a convergence test

`emeans_rgb`, `emeans_rgba`, `emeans_f64`, `emeans_f32`, and `emeans` run the mini-batch EMA algorithm with a cosine-annealed step schedule:

```js
import { emeans_rgba } from "kmeans-wasm";

const palette = emeans_rgba(image.data, 16);              // 5 passes by default
const quicker = emeans_rgba(image.data, 16, 3);           // fewer passes
const pinned = emeans_rgba(image.data, 16, 5, 4096, 42);  // explicit batch size & seed
```

- `it` is the number of completed passes.
- `idxs` holds each point's assignment during the final pass; use `result.test(point)` (on `emeans`) if you need nearest-centroid queries against the finalized centroids.
- Passing `seed` makes both `kmeans*` and `emeans*` deterministic without mutating `Math.random`. When `seed` is omitted on WebAssembly, initial draws read `Math.random`.

### Arguments and errors

All entry points throw standard JavaScript `RangeError` or `TypeError` instances (`err instanceof Error`):

- `k` must be at least 2
- `dimensions` (for `*_f64`/`*_f32`) must be at least 1, and `data.length` a multiple of `dimensions`
- `max_iter` must be at least 1
- `epochs` must be at least 1
- `batch_size` must be at least 1
- `convergence_threshold` must be finite and non-negative
- All vector coordinates in `kmeans*` / `emeans*` must be finite numbers
- Packed RGB/RGBA buffers must have length divisible by 3 or 4
- `apply_palette*` requires `components` of 3 or 4, `pixels` length divisible by `components`, and non-empty `palette` divisible by `components` (`apply_palette_dithered` also requires `pixels.length === width * height * components`)

- `kmeans_rgb` and `kmeans_rgba` default `convergence_threshold` to `0.1`, below the resolution of the `u8` result. `kmeans_oklab` defaults to `1e-5` (matching OKLab's unit scale). Pass `0` to always run every iteration. `kmeans`, `kmeans_f64`, `kmeans_f32`, and `kmeans_cosine_f32` default `convergence_threshold` to `0`.

### Composable `tensor()` & high-level helpers

```js
import { tensor, extractPalette, quantizeImageData, assign_f32, inertia_f32, kmeans_cosine_f32 } from "kmeans-wasm";

// One-call perceptual palette & quantized ImageData
const swatches = extractPalette(imageData, 8, { colorSpace: "oklab", seed: 42 });
const quantized = quantizeImageData(imageData, 16, { colorSpace: "oklab", dither: true, seed: 42 });

// Composable tensor workflow over ImageData or Float32Array/Float64Array
const rgb = tensor(imageData).sliceChannels(3);
const model = rgb.cluster(16, { colorSpace: "oklab", seed: 42 });
const outImage = model.map(rgb, { dither: true }).toImageData();

// Spherical cosine clustering + batch assign / inertia on flat vectors
const embeddings = new Float32Array(vectors);
const cosModel = kmeans_cosine_f32(embeddings, 128, 32, 20, 0, 42);
const labels = assign_f32(embeddings, cosModel.centroids, 128);
const wcss = inertia_f32(embeddings, cosModel.centroids, labels, 128);
```

## Benchmarks

The reference tables come from the release WebAssembly build on Node.js 26.10.0,
measured as a median of eight calls after two warm-ups in one harness run. The
smallest rows are the noisiest because fixed overhead is a large share.

`skmeans` has no convergence threshold. The RGB and vector tables therefore give
both libraries no early exit, which is the conservative direction for
`kmeans_rgb`: in normal use it stops sooner. The real-image table gives
`skmeans` one measured run after one warm-up because it costs seconds per image;
every column is a full-image measurement, so the columns are comparable.

### Reference RGB results

100 maximum iterations.

| Test | Pixels | Colors | `kmeans_rgb` | `skmeans` | Speed-up |
| --- | ---: | ---: | ---: | ---: | ---: |
| RGB random pixels | 1,000 | 2 | 0.21 ms | 0.33 ms | 1.5× |
| RGB random pixels | 10,000 | 4 | 5.68 ms | 25.22 ms | 4.4× |
| RGB random pixels | 10,000 | 16 | 7.88 ms | 39.91 ms | 5.1× |
| RGB random pixels | 100,000 | 2 | 22.89 ms | 38.23 ms | 1.7× |
| RGB random pixels | 100,000 | 8 | 54.53 ms | 235.47 ms | 4.3× |
| RGB random pixels | 100,000 | 32 | 139.70 ms | 1355.23 ms | 9.7× |

### Reference general vector-space results

Same setup, over points of varying dimension and cluster count.

| Points | Dimensions | Clusters | `kmeans` | `kmeans_rgb` | `skmeans` | Speed-up | Packed speed-up |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 3 | 2 | 0.31 ms | 0.19 ms | 1.44 ms | 4.6× | 1.6× |
| 10,000 | 3 | 2 | 2.92 ms | 1.47 ms | 5.05 ms | 1.7× | 2.0× |
| 10,000 | 3 | 10 | 6.18 ms | 5.69 ms | 39.80 ms | 6.4× | 1.1× |
| 10,000 | 3 | 50 | 12.89 ms | 13.23 ms | 313.00 ms | 24.3× | 1.0× |
| 100,000 | 3 | 10 | 85.48 ms | 72.22 ms | 746.16 ms | 8.7× | 1.2× |
| 10,000 | 10 | 10 | 19.34 ms | — | 243.87 ms | 12.6× | — |
| 10,000 | 50 | 10 | 59.26 ms | — | 1134.01 ms | 19.1× | — |
| 10,000 | 50 | 50 | 110.90 ms | — | 3597.00 ms | 32.4× | — |

`Speed-up` is `skmeans` divided by `kmeans`. `Packed speed-up` is `kmeans`
divided by `kmeans_rgb` on the same three-dimensional points. Random points are
99.7% distinct, so the packed path saves the boundary copy rather than the
clustering work.

### Reference real-image results

Every column is a full-image measurement of the same pixels.

| Image | Pixels | Distinct | Colors | `kmeans_rgb` | `kmeans_rgba` | `skmeans` | Speed-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| blue-marble | 922,560 | 6.2% | 8 | 43.69 ms | 47.22 ms | 3920.42 ms | 89.7× |
| blue-marble | 922,560 | 6.2% | 16 | 72.08 ms | 72.37 ms | 10323.74 ms | 143.2× |
| blue-marble | 922,560 | 6.2% | 32 | 87.12 ms | 84.85 ms | 12266.39 ms | 140.8× |
| blue-marble | 922,560 | 6.2% | 64 | 97.47 ms | 100.77 ms | 22493.86 ms | 230.8× |
| city | 307,200 | 45.8% | 8 | 130.96 ms | 139.85 ms | 503.95 ms | 3.8× |
| city | 307,200 | 45.8% | 16 | 166.51 ms | 171.57 ms | 3543.80 ms | 21.3× |
| city | 307,200 | 45.8% | 32 | 193.75 ms | 214.18 ms | 4080.69 ms | 21.1× |
| city | 307,200 | 45.8% | 64 | 251.30 ms | 254.47 ms | 7553.94 ms | 30.1× |
| coast | 307,200 | 30.5% | 8 | 65.88 ms | 77.33 ms | 743.85 ms | 11.3× |
| coast | 307,200 | 30.5% | 16 | 107.01 ms | 110.12 ms | 2129.28 ms | 19.9× |
| coast | 307,200 | 30.5% | 32 | 140.00 ms | 154.31 ms | 4027.76 ms | 28.8× |
| coast | 307,200 | 30.5% | 64 | 192.80 ms | 188.14 ms | 7608.75 ms | 39.5× |
| harbour | 307,200 | 36.6% | 8 | 63.83 ms | 76.99 ms | 558.38 ms | 8.7× |
| harbour | 307,200 | 36.6% | 16 | 115.66 ms | 109.77 ms | 2001.53 ms | 17.3× |
| harbour | 307,200 | 36.6% | 32 | 145.32 ms | 158.07 ms | 3879.88 ms | 26.7× |
| harbour | 307,200 | 36.6% | 64 | 193.82 ms | 192.30 ms | 7555.43 ms | 39.0× |

### Reference e-means results

Lloyd is 100 iterations with no early convergence. e-means is five passes with
the default batch and step laws. Both sides are seeded from the same stream
before every call, so their initial centroids match. MSE is the weighted mean
squared nearest-palette distance over distinct colors, which is also the mean
over pixels.

| Image | Pixels | Colors | Lloyd MSE | e-means MSE | MSE ratio | `kmeans_rgb` | `emeans_rgb` | Speed-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| blue-marble | 922,560 | 8 | 272.84 | 221.00 | 0.810 | 43.39 ms | 8.42 ms | 5.2× |
| blue-marble | 922,560 | 16 | 103.46 | 95.65 | 0.925 | 69.57 ms | 10.09 ms | 6.9× |
| blue-marble | 922,560 | 32 | 56.08 | 50.25 | 0.896 | 80.07 ms | 11.38 ms | 7.0× |
| city | 307,200 | 8 | 958.12 | 958.06 | 1.000 | 93.81 ms | 15.52 ms | 6.0× |
| city | 307,200 | 16 | 497.16 | 485.54 | 0.977 | 145.56 ms | 17.95 ms | 8.1× |
| city | 307,200 | 32 | 270.24 | 267.15 | 0.989 | 213.02 ms | 20.88 ms | 10.2× |
| coast | 307,200 | 8 | 713.09 | 713.12 | 1.000 | 72.48 ms | 10.32 ms | 7.0× |
| coast | 307,200 | 16 | 348.70 | 348.46 | 0.999 | 109.29 ms | 12.14 ms | 9.0× |
| coast | 307,200 | 32 | 226.84 | 204.96 | 0.904 | 146.12 ms | 14.61 ms | 10.0× |
| harbour | 307,200 | 8 | 1062.40 | 1062.43 | 1.000 | 69.72 ms | 13.13 ms | 5.3× |
| harbour | 307,200 | 16 | 492.09 | 492.11 | 1.000 | 123.54 ms | 15.20 ms | 8.1× |
| harbour | 307,200 | 32 | 256.51 | 250.03 | 0.975 | 177.25 ms | 18.41 ms | 9.6× |

Median five-epoch speed-up is about `8.1x`; three epochs are faster, around `11.8x` median.

### Reference mapping results

The baseline is a per-pixel search over the palette, memoised by packed color.
Both columns are byte-identical on every row.

Median of eight measured calls after two warm-ups, one harness run.

| Image | Pixels | Distinct | Colors | `apply_palette` | JavaScript loop | Speed-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| blue-marble | 922,560 | 6.2% | 8 | 7.96 ms | 22.09 ms | 2.78× |
| blue-marble | 922,560 | 6.2% | 16 | 6.58 ms | 18.21 ms | 2.77× |
| blue-marble | 922,560 | 6.2% | 32 | 8.45 ms | 22.49 ms | 2.66× |
| blue-marble | 922,560 | 6.2% | 64 | 8.92 ms | 24.92 ms | 2.79× |
| city | 307,200 | 45.8% | 8 | 6.46 ms | 17.56 ms | 2.72× |
| city | 307,200 | 45.8% | 16 | 6.31 ms | 17.94 ms | 2.84× |
| city | 307,200 | 45.8% | 32 | 6.82 ms | 21.23 ms | 3.11× |
| city | 307,200 | 45.8% | 64 | 7.79 ms | 35.92 ms | 4.61× |
| coast | 307,200 | 30.5% | 8 | 4.14 ms | 10.13 ms | 2.44× |
| coast | 307,200 | 30.5% | 16 | 4.45 ms | 11.84 ms | 2.66× |
| coast | 307,200 | 30.5% | 32 | 4.77 ms | 15.40 ms | 3.23× |
| coast | 307,200 | 30.5% | 64 | 5.40 ms | 21.56 ms | 3.99× |
| harbour | 307,200 | 36.6% | 8 | 5.13 ms | 10.32 ms | 2.01× |
| harbour | 307,200 | 36.6% | 16 | 5.27 ms | 12.50 ms | 2.37× |
| harbour | 307,200 | 36.6% | 32 | 5.74 ms | 15.83 ms | 2.76× |
| harbour | 307,200 | 36.6% | 64 | 6.60 ms | 22.76 ms | 3.45× |

Above roughly half distinct, a per-pixel search becomes competitive again. A
call on input that does not repeat at all costs about 0.83× because the table
build is wasted before the fallback search.

## Credits

The clustering core is Hamerly k-means, from Grant Hamerly and Charles Elkan,
*Efficient Algorithms for Clustering with Bounds*, *Data Mining and Knowledge
Discovery* 24(3), 581-606, 2010. It accelerates the iteration Stuart Lloyd
described in *Least Squares Quantization in PCM*, *IEEE Transactions on
Information Theory* 28(2), 129-137, 1982, [doi][lloyd].

The e-means entry points follow Bessa, Mazaré, Szilvasy, Touvron, Picard, Douze
and Jégou, *e-means: outperforming k-means (in one-tenth the epochs)*,
[arXiv:2611.09501][emeans], and the reference implementation in Faiss
`contrib/e_means`.

Reducing packed input to its distinct colors before clustering follows M. Emre
Celebi, *Fast Color Quantization Using Weighted Sort-Means Clustering*, *JOSA A*
26(11), 2009, [doi][celebi2], and *Improving the Performance of K-Means for Color
Quantization*, [arXiv:1101.0395][celebi].

[lloyd]: https://doi.org/10.1109/TIT.1982.1056489
[emeans]: https://arxiv.org/abs/2611.09501
[celebi]: https://arxiv.org/abs/1101.0395
[celebi2]: https://doi.org/10.1364/JOSAA.26.002434

## Contributing

Pull requests and issues are welcome. Add tests for new features and bug fixes.
From version 3.2.0 onward, much of the implementation and test engineering was
built in collaboration with AI coding assistants.

## License

[MIT](./LICENSE_MIT)
