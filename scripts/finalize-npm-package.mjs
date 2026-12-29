#!/usr/bin/env node

import { existsSync } from "node:fs";
import { copyFile, readFile, readdir, writeFile } from "node:fs/promises";
import { resolve } from "node:path";

const outputDirectory = resolve(process.argv[2] ?? "pkg");
const readmePath = resolve("README.md");
const manifestPath = resolve(outputDirectory, "package.json");
const manifest = JSON.parse(await readFile(manifestPath, "utf8"));

if (!manifest.name || !manifest.version || !manifest.main || !manifest.types) {
  throw new Error(`Incomplete wasm-pack manifest: ${manifestPath}`);
}

const VALUE_EXPORTS = [
  "HamerlyOperator",
  "apply_palette",
  "apply_palette_dithered",
  "apply_palette_dithered_oklab",
  "apply_palette_indices",
  "apply_palette_oklab",
  "assign_f32",
  "assign_f64",
  "emeans",
  "emeans_cosine_f32",
  "emeans_f32",
  "emeans_f64",
  "emeans_oklab",
  "emeans_rgb",
  "emeans_rgba",
  "emeans_step_f32",
  "inertia_f32",
  "inertia_f64",
  "kmeans",
  "kmeans_1d_optimal",
  "kmeans_cosine_f32",
  "kmeans_f32",
  "kmeans_f64",
  "kmeans_oklab",
  "kmeans_pp_f32",
  "kmeans_pp_f64",
  "kmeans_rgb",
  "kmeans_rgba",
  "silhouette_f32",
  "silhouette_f64",
];

const TYPE_EXPORTS = [
  "ByteBuffer",
  "IEmeansStepResultF32",
  "IFlatKmeansResultF32",
  "IFlatKmeansResultF64",
  "IKmeansResult",
];

const exportList = VALUE_EXPORTS.join(",\n  ");
const typeList = TYPE_EXPORTS.join(",\n  ");

const HELPER_DTS = `
export type TensorData = ByteBuffer | Float32Array | Float64Array;
export type TensorDtype = "u8" | "f32" | "f64";

export interface ITensorClusterOptions {
  solver?: "kmeans" | "emeans";
  algorithm?: "kmeans" | "emeans";
  metric?: "euclidean" | "cosine";
  colorSpace?: "srgb" | "oklab";
  optimal?: boolean;
  init?: "forgy" | "kmeans++";
  initialCentroids?: Tensor | Float32Array | Float64Array | null;
  maxIter?: number;
  convergenceThreshold?: number | null;
  epochs?: number | null;
  batchSize?: number | null;
  seed?: number | null;
}

export interface ITensorInitCentroidsOptions {
  method?: "kmeans++";
  seed?: number | null;
}

export interface ITensorSilhouetteOptions {
  maxSamples?: number | null;
  seed?: number | null;
}

export interface ITensorUpdateOptions {
  alpha?: number;
}

export interface IAutoClusterOptions extends ITensorClusterOptions {
  kMin?: number;
  kMax?: number;
  criterion?: "silhouette" | "elbow";
  maxSamples?: number | null;
}

export interface IAutoClusterScore {
  k: number;
  score: number;
}

export interface IAutoClusterResult {
  bestK: number;
  model: ITensorClusterResult;
  scores: IAutoClusterScore[];
}

export interface ITensorMapOptions {
  colorSpace?: "srgb" | "oklab";
  dither?: boolean;
}

export interface ITensorClusterResult {
  k: number;
  it: number | null;
  centroids: Tensor;
  idxs: Uint32Array | null;
  counts?: Float64Array;
  assign(x: Tensor): Uint32Array;
  inertia(x?: Tensor): number;
  update?(batch: Tensor | Float32Array, options?: ITensorUpdateOptions): ITensorClusterResult;
  map(x: Tensor, options?: ITensorMapOptions): Tensor;
}

export interface ITensorOperatorOptions {
  rank?: number | null;
}

export interface ITensorOperator {
  readonly rows: number;
  readonly dims: number;
  readonly rank: number;
  apply(k: number, options?: ITensorClusterOptions): ITensorClusterResult;
  assign(centroids: Tensor | Float32Array | Float64Array): Uint32Array;
  inertia(centroids: Tensor | Float32Array | Float64Array): number;
  autoCluster(options?: IAutoClusterOptions): IAutoClusterResult;
  dispose(): void;
}

export interface Tensor {
  readonly data: TensorData;
  readonly shape: readonly number[];
  readonly dtype: TensorDtype;
  readonly dims: number;
  readonly rows: number;
  reshape(newShape: number[]): Tensor;
  sliceChannels(count: number): Tensor;
  normalize(): Tensor;
  assign(centroids: Tensor | TensorData): Uint32Array;
  inertia(centroids: Tensor | TensorData, idxs?: Uint32Array): number;
  initCentroids(k: number, options?: ITensorInitCentroidsOptions): Tensor;
  silhouette(idxs: Uint32Array, options?: ITensorSilhouetteOptions): number;
  autoCluster(options?: IAutoClusterOptions): IAutoClusterResult;
  operator(options?: ITensorOperatorOptions): ITensorOperator;
  map(palette: Tensor | ByteBuffer, options?: ITensorMapOptions): Tensor;
  toImageData(): ImageData;
  cluster(k: number, options?: ITensorClusterOptions): ITensorClusterResult;
}

export interface IPaletteEntry {
  r: number;
  g: number;
  b: number;
  a: number;
  hex: string;
  count: number;
  share: number;
}

export interface IExtractPaletteOptions {
  components?: 3 | 4;
  colorSpace?: "srgb" | "oklab";
  algorithm?: "kmeans" | "emeans";
  solver?: "kmeans" | "emeans";
  maxIter?: number;
  convergenceThreshold?: number | null;
  epochs?: number | null;
  batchSize?: number | null;
  seed?: number | null;
}

export interface IQuantizeImageOptions extends IExtractPaletteOptions {
  dither?: boolean;
}

/**
 * Wraps an ImageData, TypedArray (+ shape), or existing Tensor into a composable row-major Tensor view.
 */
export function tensor(
  input: Tensor | ImageData | { data: ByteBuffer; width: number; height: number; colorSpace?: string } | TensorData,
  shape?: number[],
): Tensor;

/**
 * Extracts a dominance-sorted palette with RGB/RGBA channels, hex strings, pixel counts, and shares.
 */
export function extractPalette(
  input: ImageData | { data: ByteBuffer; width: number; height: number; colorSpace?: string } | ByteBuffer,
  k: number,
  options?: IExtractPaletteOptions,
): IPaletteEntry[];

/**
 * Quantizes an ImageData (or ImageData-like object) directly to a new ImageData using sRGB or OKLab clustering.
 */
export function quantizeImageData(
  input: ImageData | { data: ByteBuffer; width: number; height: number; colorSpace?: string },
  k: number,
  options?: IQuantizeImageOptions,
): ImageData;
`;

const HELPER_BINDINGS = `export const tensor = makeTensorFactory(wasm);
export const extractPalette = makeExtractPalette(wasm, tensor);
export const quantizeImageData = makeQuantizeImageData(wasm, tensor);`;

const nodeEntry = `/* @ts-self-types="./index.d.ts" */
import { readFileSync } from "node:fs";
import * as wasm from "./kmeans_wasm.js";
import { makeExtractPalette, makeQuantizeImageData, makeTensorFactory } from "./helpers.mjs";

wasm.initSync({ module: readFileSync(new URL("./kmeans_wasm_bg.wasm", import.meta.url)) });

${HELPER_BINDINGS}

export {
  ${exportList},
} from "./kmeans_wasm.js";
`;

const browserEntry = `/* @ts-self-types="./index.d.ts" */
import init, * as wasm from "./kmeans_wasm.js";
import { makeExtractPalette, makeQuantizeImageData, makeTensorFactory } from "./helpers.mjs";

await init({ module_or_path: new URL("./kmeans_wasm_bg.wasm", import.meta.url) });

${HELPER_BINDINGS}

export {
  ${exportList},
} from "./kmeans_wasm.js";
`;

const wasmBytes = await readFile(resolve(outputDirectory, "kmeans_wasm_bg.wasm"));
const wasmBase64 = wasmBytes.toString("base64");

const inlineEntry = `/* @ts-self-types="./inline.d.ts" */
import initWasm, { initSync as initWasmSync } from "./kmeans_wasm.js";
import * as wasm from "./kmeans_wasm.js";
import { makeExtractPalette, makeQuantizeImageData, makeTensorFactory } from "./helpers.mjs";

const WASM_BASE64 = "${wasmBase64}";

function decodeBase64(base64) {
  if (typeof Uint8Array.fromBase64 === "function") {
    return Uint8Array.fromBase64(base64);
  }
  if (typeof Buffer !== "undefined") {
    return new Uint8Array(Buffer.from(base64, "base64"));
  }
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

let ready;
export default function init() {
  if (!ready) {
    ready = initWasm({ module_or_path: decodeBase64(WASM_BASE64) }).catch((err) => {
      ready = undefined;
      throw err;
    });
  }
  return ready;
}

export function initSync() {
  return initWasmSync({ module: decodeBase64(WASM_BASE64) });
}

${HELPER_BINDINGS}

export {
  ${exportList},
} from "./kmeans_wasm.js";
`;

const indexDts = `export type {
  ${typeList},
} from "./kmeans_wasm.js";

export {
  ${exportList},
} from "./kmeans_wasm.js";
${HELPER_DTS}`;

const inlineDts = `export type {
  InitOutput,
  ${typeList},
} from "./kmeans_wasm.js";

export {
  ${exportList},
} from "./kmeans_wasm.js";
${HELPER_DTS}
import type { InitOutput } from "./kmeans_wasm.js";
export default function init(): Promise<InitOutput>;
export function initSync(): InitOutput;
`;

const gpuNodeEntry = `/* @ts-self-types="./gpu.d.ts" */
import {
  createGpuDatasetImpl,
  getGpuDevice,
  isWebGpuSupported,
  kmeansF32GpuImpl,
  releaseGpuDevice,
} from "./gpu-core.mjs";

const loadCpuFallback = () => import("./node.mjs");

export { getGpuDevice, isWebGpuSupported, releaseGpuDevice };

export function kmeans_f32_gpu(data, dimensions, k, options) {
  return kmeansF32GpuImpl(data, dimensions, k, options, loadCpuFallback);
}

export function createGpuDataset(data, dimensions, options) {
  return createGpuDatasetImpl(data, dimensions, options, loadCpuFallback);
}
`;

const gpuBrowserEntry = `/* @ts-self-types="./gpu.d.ts" */
import {
  createGpuDatasetImpl,
  getGpuDevice,
  isWebGpuSupported,
  kmeansF32GpuImpl,
  releaseGpuDevice,
} from "./gpu-core.mjs";

const loadCpuFallback = () => import("./browser.mjs");

export { getGpuDevice, isWebGpuSupported, releaseGpuDevice };

export function kmeans_f32_gpu(data, dimensions, k, options) {
  return kmeansF32GpuImpl(data, dimensions, k, options, loadCpuFallback);
}

export function createGpuDataset(data, dimensions, options) {
  return createGpuDatasetImpl(data, dimensions, options, loadCpuFallback);
}
`;

await Promise.all([
  writeFile(resolve(outputDirectory, "node.mjs"), nodeEntry),
  writeFile(resolve(outputDirectory, "browser.mjs"), browserEntry),
  writeFile(resolve(outputDirectory, "inline.mjs"), inlineEntry),
  writeFile(resolve(outputDirectory, "index.d.ts"), indexDts),
  writeFile(resolve(outputDirectory, "inline.d.ts"), inlineDts),
  writeFile(resolve(outputDirectory, "gpu-node.mjs"), gpuNodeEntry),
  writeFile(resolve(outputDirectory, "gpu-browser.mjs"), gpuBrowserEntry),
  copyFile(resolve("js/helpers.mjs"), resolve(outputDirectory, "helpers.mjs")),
  copyFile(resolve("js/gpu-core.mjs"), resolve(outputDirectory, "gpu-core.mjs")),
  copyFile(resolve("js/gpu.d.ts"), resolve(outputDirectory, "gpu.d.ts")),
]);

const collaborators = Array.isArray(manifest.collaborators)
  ? manifest.collaborators
  : [];
const [author, ...contributors] = collaborators;

if (author && !manifest.author) {
  manifest.author = author;
}

if (contributors.length > 0 && !manifest.contributors) {
  manifest.contributors = collaborators.slice(1);
}

delete manifest.collaborators;

const repositoryUrl = "git+https://github.com/vusolapohvistr/kmeans-wasm.git";
const licenseFiles = (await readdir(outputDirectory)).filter((file) =>
  /^LICEN[CS]E/i.test(file),
);
const hasSnippets = existsSync(resolve(outputDirectory, "snippets"));

manifest.main = "node.mjs";
manifest.types = "index.d.ts";
manifest.engines = {
  node: ">=20.0.0",
};
manifest.sideEffects = ["./node.mjs", "./browser.mjs"];
manifest.keywords = [
  "kmeans",
  "k-means",
  "e-means",
  "clustering",
  "color-quantization",
  "oklab",
  "cosine",
  "quantize",
  "palette",
  "dominant-colors",
  "image-processing",
  "canvas",
  "tensor",
  "webassembly",
  "wasm",
  "simd",
  "webgpu",
  "gpu",
  "embeddings",
  "machine-learning",
  "typescript",
];
manifest.files = [
  ...new Set([
    ...(manifest.files ?? []),
    "node.mjs",
    "browser.mjs",
    "inline.mjs",
    "helpers.mjs",
    "index.d.ts",
    "inline.d.ts",
    "gpu-core.mjs",
    "gpu-node.mjs",
    "gpu-browser.mjs",
    "gpu.d.ts",
    ...licenseFiles,
    ...(hasSnippets ? ["snippets"] : []),
  ]),
];
manifest.repository = {
  type: "git",
  url: repositoryUrl,
};
manifest.bugs = {
  url: "https://github.com/vusolapohvistr/kmeans-wasm/issues",
};
manifest.exports = {
  ".": {
    node: {
      types: "./index.d.ts",
      default: "./node.mjs",
    },
    types: "./index.d.ts",
    import: "./browser.mjs",
    default: "./browser.mjs",
  },
  "./web": {
    types: "./kmeans_wasm.d.ts",
    import: "./kmeans_wasm.js",
    default: "./kmeans_wasm.js",
  },
  "./inline": {
    types: "./inline.d.ts",
    import: "./inline.mjs",
    default: "./inline.mjs",
  },
  "./gpu": {
    node: {
      types: "./gpu.d.ts",
      default: "./gpu-node.mjs",
    },
    types: "./gpu.d.ts",
    import: "./gpu-browser.mjs",
    default: "./gpu-browser.mjs",
  },
};
manifest.publishConfig = {
  ...manifest.publishConfig,
  access: "public",
};

await writeFile(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`);
await copyFile(readmePath, resolve(outputDirectory, "README.md"));
