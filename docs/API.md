# API Reference & Usage Guide

Full usage guide for `kmeans-wasm`. See [README.md](../README.md) for the quick start and [BENCHMARKS.md](./BENCHMARKS.md) for full benchmark tables.

## Environments & bundler tips

| Import path | Initialization | Best for |
| --- | --- | --- |
| `"kmeans-wasm"` | Automatic (Node `fs` or browser `fetch` + top-level `await`) | Node.js 20+, Vite, Webpack 5, Next.js, modern ESM browsers |
| `"kmeans-wasm/inline"` | Call `await init()` or `initSync()` once (WASM embedded as base64) | Environments without `.wasm` asset bundling or top-level `await` |
| `"kmeans-wasm/web"` | Call `await init(urlOrBytes)` explicitly | Custom WASM hosting, CDNs, or manual caching |
| `"kmeans-wasm/gpu"` | Async tiled WebGPU with automatic WASM fallback | Large high-dimensional `Float32Array` embeddings (`D >= 64`) |

```js
// Zero-asset / zero-bundler-plugin usage (e.g. legacy bundlers or inline workers):
import init, { initSync, kmeans_rgb } from "kmeans-wasm/inline";
await init(); // or initSync();
```

- **Vite:** If pre-bundling complains about top-level `await` or `.wasm` URLs, add `optimizeDeps: { exclude: ["kmeans-wasm"] }` in `vite.config.ts` (or import `"kmeans-wasm/inline"`).
- **Next.js (App Router / Server Components):** Use `"kmeans-wasm"` in Node routes/server actions or import `"kmeans-wasm/inline"` inside `"use client"` components/workers if your Webpack/Turbopack config does not emit `.wasm` assets.
- **Web Workers:** Both `"kmeans-wasm"` and `"kmeans-wasm/inline"` (`initSync()`) run cleanly off the main thread in dedicated workers.
- **CSP safety:** Zero `eval` / `new Function` anywhere—safe under Chrome Manifest V3, Electron, and hardened SSR policies.

## Complete export table

| Export | Input | Returns | Notes |
| --- | --- | --- | --- |
| `kmeans_rgb` / `kmeans_rgba` | `Uint8Array \| Uint8ClampedArray` (3 \| 4 per px) | `Uint8Array` | Exact Hamerly with Celebi distinct-color reduction (`32³` Kanungo cell contraction on dense sRGB) |
| `kmeans_oklab` / `emeans_oklab` | `Uint8Array \| Uint8ClampedArray` (3/px) | `Uint8Array` | Perceptual OKLab color quantization |
| `emeans_rgb` / `emeans_rgba` | `Uint8Array \| Uint8ClampedArray` (3 \| 4 per px) | `Uint8Array` | Mini-batch EMA with fixed pass budget |
| `kmeans_f64` / `kmeans_f32` | flat typed data, `dimensions`, `k`, `max_iter`, `tol?`, `seed?`, `initial_centroids?` | `{ k, it, dimensions, centroids, idxs }` | Exact Hamerly / Elkan, 1D radix sort, Dual-Gram, and global-scale `i16x8` Cauchy–Schwarz acceleration |
| `emeans_f64` / `emeans_f32` | flat typed data, `dimensions`, `k`, `epochs?`, `batch_size?`, `seed?` | `{ k, it, dimensions, centroids, idxs }` | Stochastic mini-batch EMA over flat vectors |
| `kmeans_cosine_f32` / `emeans_cosine_f32` | `Float32Array`, `dimensions`, ... | `{ k, it, dimensions, centroids, idxs }` | Spherical cosine clustering (L2-normalizes rows & centroids) |
| `kmeans_pp_f32` / `kmeans_pp_f64` | flat typed data, `dimensions`, `k`, `seed?` | `Float32Array` / `Float64Array` | Exact D²-weighted k-means++ seeding with metric-ball & shell pruning |
| `kmeans_1d_optimal` | `Float64Array`, `k` | `{ k, it, dimensions: 1, centroids, idxs }` | Provably globally optimal 1D clustering (Monge DP) |
| `HamerlyOperator` | `new (Float64Array, dimensions, subspace_rank?)` | operator class | Reusable Pythagorean-subspace & global-scale `i16x8` Hamerly operator (`.apply`, `.assign`, `.inertia`, `.free`) |
| `emeans_step_f32` | `data`, `centroids`, `counts`, `dimensions`, `alpha` | `{ centroids, counts, idxs }` | Pure-functional online / streaming mini-batch step |
| `assign_f32` / `assign_f64` | `data`, `centroids`, `dimensions` | `Uint32Array` | SIMD & global-scale `i16x8` batch assignment (1D bisection for `k > 8`) |
| `inertia_f32` / `inertia_f64` | `data`, `centroids`, `idxs`, `dimensions` | `number` | Exact WCSS / inertia computed in `f64` |
| `silhouette_f32` / `silhouette_f64` | `data`, `idxs`, `dimensions`, `max_samples?`, `seed?` | `number` | Exact/sampled mean silhouette score (`O(m log m + mk)` in 1D, `4×4` centered Gram in ND) |
| `apply_palette` / `apply_palette_oklab` | `pixels`, `palette`, `components` (3 \| 4) | `Uint8Array` (RGBA) | Fast lazy `16³ → 32³` exact RGB cell grid / table-probed mapping |
| `apply_palette_indices` | `pixels`, `palette`, `components` (3 \| 4) | `Uint32Array` | Palette index per pixel (GIF / PNG-8 / WebGL) |
| `apply_palette_dithered` / `apply_palette_dithered_oklab` | `pixels`, `width`, `height`, `palette`, `components` | `Uint8Array` (RGBA) | Floyd–Steinberg error-diffusion dithering in sRGB (cell grid) or OKLab |
| `kmeans` / `emeans` | `Array<Array<number>>` | `{ k, it, centroids, idxs, test }` | Convenience API for nested JS arrays |
| `extractPalette` | `ImageData \| ByteBuffer`, `k`, `options?` | `IPaletteEntry[]` | Dominance-sorted palette with `{ r, g, b, a, hex, count, share }` |
| `quantizeImageData` | `ImageData`, `k`, `options?` | `ImageData` | One-call sRGB/OKLab quantization with optional dithering |
| `tensor` | `ImageData \| TypedArray + shape` | `Tensor` | Composable view with `.cluster()`, `.autoCluster()`, `.initCentroids()`, `.silhouette()`, `.operator()`, `.assign()`, `.inertia()`, `.map()`, `.toImageData()` |
| `kmeans_f32_gpu` / `createGpuDataset` (`"kmeans-wasm/gpu"`) | `Float32Array`, `dimensions`, `options?` | `Promise<...>` | Async WebGPU clustering with automatic WASM CPU fallback |

## Flat vector clustering (`Float64Array` / `Float32Array`)

```ts
import {
  kmeans_f32,
  kmeans_pp_f32,
  kmeans_cosine_f32,
  emeans_f64,
  assign_f32,
  inertia_f32,
  silhouette_f32,
} from "kmeans-wasm";

const vectors = new Float32Array([
  0, 0, 0,
  0.1, 0.2, 0.1,
  10, 10, 10,
  10.2, 9.9, 10.1,
]);

// Optional k-means++ warm start
const seeds = kmeans_pp_f32(vectors, 3, 2, 42);
const result = kmeans_f32(vectors, 3, 2, 100, 1e-4, 42, seeds);
const score = silhouette_f32(vectors, result.idxs, 3, 0, null);

// Cosine clustering + batch assign / inertia
const cos = kmeans_cosine_f32(vectors, 3, 2, 20, 0, 42);
const labels = assign_f32(vectors, cos.centroids, 3);
const wcss = inertia_f32(vectors, cos.centroids, labels, 3);

const fast = emeans_f64(new Float64Array(vectors), 3, 2, 5, null, 42);
```

## Globally optimal 1D, streaming updates & ND subspace operator

```ts
import { kmeans_1d_optimal, emeans_step_f32, HamerlyOperator, tensor } from "kmeans-wasm";

// 1. Provably globally optimal 1D k-means (Monge divide-and-conquer DP)
const opt1d = kmeans_1d_optimal(new Float64Array([0, 0.1, 10, 10.1, 50, 50.1]), 3);
// Or via tensor():
const m1d = tensor(new Float64Array([0, 0.1, 10, 10.1, 50, 50.1]), [6, 1]).cluster(3, { optimal: true });

// 2. Pure-functional online / streaming mini-batch EMA update
const base = tensor(vectors, [4, 3]).cluster(2, { init: "kmeans++", seed: 42 });
const updated = base.update(new Float32Array([0.2, 0.1, 0.0]), { alpha: 0.25 });
// Direct WASM form:
const step = emeans_step_f32(vectors, base.centroids.data, base.counts, 3, 0.25);

// 3. Reusable ND Pythagorean-subspace HamerlyOperator (best for low-rank embeddings)
const op = new HamerlyOperator(new Float64Array(vectors), 3, 8);
try {
  const res = op.apply(2, 30, 0, 42, null);
  const idxs = op.assign(res.centroids);
  const wcss = op.inertia(res.centroids);
} finally {
  op.free();
}
```

`tensor(data, [n, d]).operator({ rank })` wraps `HamerlyOperator` with `.apply()`, `.assign()`, `.inertia()`, `.autoCluster()`, and `.dispose()`.

## Quantizing & dithering images

```js
import {
  kmeans_rgba,
  apply_palette,
  apply_palette_dithered,
  apply_palette_dithered_oklab,
  extractPalette,
  quantizeImageData,
} from "kmeans-wasm";

const context = canvas.getContext("2d", { willReadFrequently: true });
const image = context.getImageData(0, 0, canvas.width, canvas.height);

// Uint8ClampedArray (image.data) is accepted directly
const palette = kmeans_rgba(image.data, 16, 30, 0.1, 42);
const flat = apply_palette(image.data, palette, 4);
const dithered = apply_palette_dithered(image.data, canvas.width, canvas.height, palette, 4);

// Perceptual OKLab palette + OKLab Floyd-Steinberg dithering
const swatches = extractPalette(image, 8, { colorSpace: "oklab", seed: 42 });
const quantized = quantizeImageData(image, 16, { colorSpace: "oklab", dither: true, seed: 42 });

// Direct OKLab dither over RGB/RGBA buffers
const okDither = apply_palette_dithered_oklab(rgbBytes, canvas.width, canvas.height, rgbPalette, 3);
```

`apply_palette` and `apply_palette_indices` use a lazy `16³ → 32³` exact integer Voronoi cell grid for RGB palettes (`k <= 256`, `>= 1,024` pixels) and resolve distinct colors once with a table probe otherwise. Ties go to the lower palette index, matching the clustering core. Pass `3` with `kmeans_rgb` and `apply_palette*` writes an opaque alpha (`255`).

## Composable `tensor()` & `autoCluster()`

```js
import { tensor } from "kmeans-wasm";

const rgb = tensor(imageData).sliceChannels(3);
const model = rgb.cluster(16, { colorSpace: "oklab", seed: 42 });
const outImage = model.map(rgb, { colorSpace: "oklab", dither: true }).toImageData();

// Automatic k selection via silhouette or elbow
const { bestK, model: bestModel, scores } = tensor(embeddings, [n, d]).autoCluster({
  kMin: 2,
  kMax: 8,
  criterion: "silhouette", // or "elbow"
  init: "kmeans++",
  seed: 42,
});
```

## e-means (fixed pass budget)

`emeans_rgb`, `emeans_rgba`, `emeans_oklab`, `emeans_f64`, `emeans_f32`, `emeans_cosine_f32`, and `emeans` run mini-batch EMA with a cosine-annealed step schedule:

```js
import { emeans_rgba } from "kmeans-wasm";

const palette = emeans_rgba(image.data, 16);             // 5 passes by default
const quicker = emeans_rgba(image.data, 16, 3);          // fewer passes
const pinned = emeans_rgba(image.data, 16, 5, 4096, 42); // explicit batch size & seed
```

- `it` is the number of completed passes.
- `idxs` holds each point's assignment during the final pass; use `result.test(point)` (on `emeans`) if you need nearest-centroid queries against the finalized centroids.
- Passing `seed` makes both `kmeans*` and `emeans*` deterministic without mutating `Math.random`. When `seed` is omitted on WebAssembly, initial draws read `Math.random`.

## WebGPU (`"kmeans-wasm/gpu"`)

```ts
import { createGpuDataset, kmeans_f32_gpu, releaseGpuDevice } from "kmeans-wasm/gpu";

const result = await kmeans_f32_gpu(embeddingsF32, 384, 64, {
  metric: "cosine", // or "euclidean" (default)
  maxIter: 25,
  convergenceThreshold: 1e-4,
  seed: 42,
});
// result.backend is "webgpu" (or "wasm-cpu" when falling back automatically)

const dataset = await createGpuDataset(embeddingsF32, 384, { metric: "cosine" });
try {
  const k16 = await dataset.kmeans(16, { seed: 42 });
  const k32 = await dataset.kmeans(32, { seed: 42 });
} finally {
  dataset.dispose();
}
```

- When WebGPU is unavailable or `pointCount * dimensions * k < 50_000_000` (configurable via `minWorkForGpu` or `fallbackToCpu: false`), it transparently falls back to WebAssembly CPU.
- `inertia` reports total squared Euclidean distance in `"euclidean"` mode, and `sum(1 - cos(theta))` in `"cosine"` mode.
- The first call caches the `GPUDevice` and compiled pipelines; call `releaseGpuDevice()` to free it explicitly or pass `{ device }`.
- Pass `skipValidation: true` if you already verified the `Float32Array` contains only finite numbers.

## Nested JS arrays

```js
import { kmeans } from "kmeans-wasm";

const result = kmeans([[1, 2], [2, 3], [3, 4], [4, 5]], 3, 1_000, 0.001, 42);
const cluster = result.test([2.5, 3.5]);
const byManhattan = result.test([2.5, 3.5], (a, b) =>
  a.reduce((sum, value, i) => sum + Math.abs(value - b[i]), 0),
);
```

## Arguments, defaults & errors

All entry points throw standard JavaScript `RangeError` or `TypeError` instances (`err instanceof Error`):

- `k` must be at least 2 (except `kmeans_pp_*` and `kmeans_1d_optimal`, which allow `k >= 1`)
- `dimensions` (for `*_f64` / `*_f32`) must be at least 1, and `data.length` a multiple of `dimensions`
- `max_iter`, `epochs`, and `batch_size` must be at least 1
- `convergence_threshold` must be finite and non-negative
- `alpha` (for `emeans_step_f32`) must be in `(0, 1]`; `counts` must be non-negative and finite
- `subspace_rank` (for `HamerlyOperator`) must be at least 1 if provided
- All vector coordinates must be finite numbers
- Packed RGB/RGBA buffers must have length divisible by 3 or 4
- `apply_palette*` requires `components` of 3 or 4, `pixels` length divisible by `components`, and non-empty `palette` divisible by `components` (`apply_palette_dithered*` also requires `pixels.length === width * height * components`)

**Default `convergence_threshold`:**
- `kmeans_rgb`, `kmeans_rgba`: `0.1`
- `kmeans_oklab`: `1e-5`
- `kmeans`, `kmeans_f64`, `kmeans_f32`, `kmeans_cosine_f32`, `HamerlyOperator.apply`: `0`
