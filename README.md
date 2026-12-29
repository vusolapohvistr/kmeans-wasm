# kmeans-wasm

Fast, deterministic **k-means** (Hamerly) and stochastic **e-means** clustering in Rust compiled to WebAssembly (`simd128`), with zero-config ESM support for Node.js, Vite, Webpack, Next.js, and browsers.

[![npm version](https://img.shields.io/npm/v/kmeans-wasm.svg)](https://www.npmjs.com/package/kmeans-wasm)
[![CI](https://github.com/vusolapohvistr/kmeans-wasm/actions/workflows/ci.yml/badge.svg)](https://github.com/vusolapohvistr/kmeans-wasm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE_MIT)

- **Try it live:** [Interactive browser playground](https://vusolapohvistr.github.io/kmeans-wasm/)
- **CSP-safe & TypeScript-first:** zero `eval`, full `.d.ts` definitions, accepts `Uint8Array` and `Uint8ClampedArray` (`ImageData.data`) directly

## Install

```sh
npm install kmeans-wasm
```

## Quick start

```js
import { kmeans_rgba, apply_palette, tensor } from "kmeans-wasm";

// Image quantization (ImageData.data directly)
const image = ctx.getImageData(0, 0, canvas.width, canvas.height);
const palette = kmeans_rgba(image.data, 16, 30, 0.1, 42);
const quantized = apply_palette(image.data, palette, 4);

// Composable vector / embedding clustering
const { bestK, model } = tensor(embeddingsF32, [n, d]).autoCluster({
  kMin: 2,
  kMax: 8,
  init: "kmeans++",
  seed: 42,
});
```

## Entry points

| Import path | Initialization | Best for |
| --- | --- | --- |
| `"kmeans-wasm"` | Automatic | Node.js 20+, Vite, Webpack 5, Next.js, ESM browsers |
| `"kmeans-wasm/inline"` | `await init()` or `initSync()` | Zero `.wasm` asset config / workers |
| `"kmeans-wasm/web"` | `await init(urlOrBytes)` | Custom WASM hosting or CDNs |
| `"kmeans-wasm/gpu"` | Async WebGPU + CPU fallback | Large `Float32Array` embeddings (`D >= 64`) |

## API at a glance

| Group | Exports | Purpose |
| --- | --- | --- |
| **Colors & palettes** | `kmeans_rgb`, `kmeans_rgba`, `kmeans_oklab`, `emeans_*`, `extractPalette`, `quantizeImageData` | sRGB & perceptual OKLab quantization with distinct-color reduction |
| **Palette mapping** | `apply_palette`, `apply_palette_oklab`, `apply_palette_indices`, `apply_palette_dithered`, `apply_palette_dithered_oklab` | Table-probed mapping, indices, and sRGB/OKLab Floyd–Steinberg dithering |
| **Vectors & cosine** | `kmeans_f32`, `kmeans_f64`, `emeans_f32`, `emeans_f64`, `kmeans_cosine_f32`, `emeans_cosine_f32`, `kmeans`, `emeans` | Flat typed-array, spherical cosine, and nested JS array clustering |
| **Initialization & metrics** | `kmeans_pp_f32`, `kmeans_pp_f64`, `assign_f32`, `assign_f64`, `inertia_f32`, `inertia_f64`, `silhouette_f32`, `silhouette_f64` | k-means++ seeding, SIMD assignment, WCSS, and silhouette score |
| **Advanced & composable** | `tensor`, `kmeans_1d_optimal`, `emeans_step_f32`, `HamerlyOperator` | Composable API, optimal 1D DP, streaming updates, ND subspace operator |
| **WebGPU** | `kmeans_f32_gpu`, `createGpuDataset` (`"kmeans-wasm/gpu"`) | Opt-in tiled WGSL solver with automatic WASM fallback |

Full examples, options, defaults, and error rules: [docs/API.md](https://github.com/vusolapohvistr/kmeans-wasm/blob/main/docs/API.md).

## Benchmarks at a glance

Release WebAssembly build on Node.js 26.10.0 (median of 8 runs after 2 warm-ups):

| Workload | Size | `k` | `kmeans-wasm` | Baseline | Speed-up |
| --- | --- | ---: | ---: | ---: | ---: |
| RGB random pixels | 100,000 px | 32 | 138.29 ms | 1,357.42 ms (`skmeans`) | **9.8×** |
| Real photo (`city`) | 307,200 px | 32 | 102.92 ms | 4,408.22 ms (`skmeans`) | **42.8×** |
| Real photo (`blue-marble`) | 922,560 px | 16 | 21.10 ms | 11,490.72 ms (`skmeans`) | **544.6×** |
| Real photo (`blue-marble`) | 922,560 px | 64 | 62.79 ms | 24,949.75 ms (`skmeans`) | **397.3×** |
| Vectors (`50D`, `kmeans`) | 10,000 pts | 50 | 113.09 ms | 4,761.27 ms (`skmeans`) | **42.1×** |
| Vectors (`1D`, `kmeans_f64`) | 50,000 pts | 16 | 0.78 ms | 105.20 ms (`skmeans`, 30 it) | **134.6×** |
| e-means (5 passes, median) | 4 photos | 8–32 | ~9–22 ms | `kmeans_rgb` (100 iters) | **~3.0×** |
| `apply_palette` (`city`) | 307,200 px | 64 | 3.44 ms | 35.38 ms (JS loop) | **10.3×** |

Full reference tables and methodology: [docs/BENCHMARKS.md](https://github.com/vusolapohvistr/kmeans-wasm/blob/main/docs/BENCHMARKS.md).

## Documentation

- [API Reference & Examples](https://github.com/vusolapohvistr/kmeans-wasm/blob/main/docs/API.md) — bundler tips, all exports, streaming, `HamerlyOperator`, WebGPU, error contract
- [Full Benchmarks](https://github.com/vusolapohvistr/kmeans-wasm/blob/main/docs/BENCHMARKS.md) — complete RGB, vector, real-image, e-means, and mapping tables
- [Interactive Playground](https://vusolapohvistr.github.io/kmeans-wasm/) — test palettes, OKLab, and dithering in the browser

## Requirements

WebAssembly SIMD (`simd128`), bulk memory, reference types, sign extension, non-trapping float-to-int, and multi-value: **Chrome 91+**, **Firefox 89+**, **Safari 16.4+**, or **Node.js 20+**.

## Credits

- Hamerly k-means: Hamerly & Elkan (2010), accelerating Lloyd (1982)
- e-means: Bessa et al., [arXiv:2611.09501](https://arxiv.org/abs/2611.09501)
- Distinct-color weighted reduction: Celebi (2009), [arXiv:1101.0395](https://arxiv.org/abs/1101.0395)

## License

[MIT](./LICENSE_MIT)
