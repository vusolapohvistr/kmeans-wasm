export interface GpuDeviceLike {
  readonly limits: Readonly<Record<string, number>>;
  readonly queue: {
    submit(commandBuffers: readonly unknown[]): void;
    writeBuffer(...args: unknown[]): void;
    onSubmittedWorkDone?: () => Promise<void>;
  };
  readonly lost?: Promise<unknown>;
  createBuffer(descriptor: unknown): unknown;
  createCommandEncoder(descriptor?: unknown): unknown;
  createShaderModule(descriptor: { code: string; label?: string }): unknown;
  createComputePipeline(descriptor: unknown): unknown;
  createBindGroup(descriptor: unknown): unknown;
  destroy?: () => void;
}

export interface IGpuKmeansOptions {
  /** Maximum number of Lloyd iterations (default: 25) */
  maxIter?: number;
  /** Stop early once total squared centroid movement falls below this threshold; 0 runs all iterations (default: 1e-4) */
  convergenceThreshold?: number | null;
  /** Iterations batched per GPU submission before checking convergence (default: 5) */
  checkEvery?: number;
  /** Deterministic SplitMix64 seed for centroid initialization (omitting reads `Math.random`) */
  seed?: number | null;
  /** Explicit initial centroids (`k * dimensions` finite `f32` values) */
  initialCentroids?: Float32Array;
  /** Optional caller-owned WebGPU device to reuse across calls */
  device?: GpuDeviceLike;
  /** Fall back to the WASM CPU solver when WebGPU is unavailable or the problem is below `minWorkForGpu` (default: true) */
  fallbackToCpu?: boolean;
  /** Minimum `pointCount * dimensions * k` operations required before dispatching on WebGPU when `device` is not supplied (default: 50_000_000) */
  minWorkForGpu?: number;
  /** WASM CPU solver to use on automatic fallback (default: "kmeans") */
  cpuFallbackSolver?: "kmeans" | "emeans";
  /** Distance metric: squared Euclidean (default) or spherical cosine dot-product */
  metric?: "euclidean" | "cosine";
  /** Skip the finite-number scan on input buffers when the caller already validated them */
  skipValidation?: boolean;
}

export interface IGpuDatasetOptions {
  /** Distance metric for this uploaded dataset (default: "euclidean") */
  metric?: "euclidean" | "cosine";
  /** Optional caller-owned WebGPU device to reuse */
  device?: GpuDeviceLike;
  /** Skip the finite-number scan on upload */
  skipValidation?: boolean;
}

export interface IGpuKmeansResult {
  /** Completed iterations (or epochs if `cpuFallbackSolver: "emeans"` was triggered) */
  it: number;
  /** Cluster count */
  k: number;
  /** Vector dimensionality */
  dimensions: number;
  /** Final flat row-major centroids (`k * dimensions` values) */
  centroids: Float32Array;
  /** Cluster index (`0..k`) assigned to each input vector */
  idxs: Uint32Array;
  /** Point count assigned to each cluster (`k` entries) */
  counts: Uint32Array;
  /** Total distortion: sum of squared Euclidean distances, or sum of `1 - cos(theta)` in cosine mode */
  inertia: number;
  /** Execution backend that produced this result */
  backend: "webgpu" | "wasm-cpu";
}

export interface IGpuDataset {
  readonly dimensions: number;
  readonly pointCount: number;
  readonly metric: "euclidean" | "cosine";
  readonly onGpu: boolean;
  kmeans(k: number, options?: Omit<IGpuKmeansOptions, "metric" | "device" | "skipValidation">): Promise<IGpuKmeansResult>;
  dispose(): void;
}

/**
 * Returns `true` if a WebGPU device is already cached or an adapter can be acquired.
 */
export function isWebGpuSupported(): Promise<boolean>;

/**
 * Acquires and caches a reusable WebGPU device (or returns `null` when unavailable).
 */
export function getGpuDevice(): Promise<GpuDeviceLike | null>;

/**
 * Destroys and clears the cached WebGPU device acquired by `getGpuDevice()`.
 */
export function releaseGpuDevice(): void;

/**
 * Clusters a flat row-major `Float32Array` on WebGPU using bank-conflict-free
 * tiled WGSL compute shaders, automatically falling back to WebAssembly CPU on
 * small inputs or runtimes without WebGPU when `fallbackToCpu` is enabled.
 */
export function kmeans_f32_gpu(
  data: Float32Array,
  dimensions: number,
  k: number,
  options?: IGpuKmeansOptions,
): Promise<IGpuKmeansResult>;

/**
 * Uploads a `Float32Array` dataset to WebGPU once (normalizing rows if
 * `metric: "cosine"`) for repeated clustering calls (e.g. elbow/k-sweep).
 */
export function createGpuDataset(
  data: Float32Array,
  dimensions: number,
  options?: IGpuDatasetOptions,
): Promise<IGpuDataset>;
