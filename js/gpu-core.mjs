const DEFAULT_MAX_ITER = 25;
const DEFAULT_CONVERGENCE_THRESHOLD = 1e-4;
const DEFAULT_CHECK_EVERY = 5;
const DEFAULT_MIN_WORK_FOR_GPU = 50_000_000;
const MAX_ITERS_PER_SUBMIT = 10;
const MAX_DRAWS_PER_PICK = 64;
const MAX_WORKGROUPS_PER_DIM = 65535;
const SPLITMIX_GAMMA = 0x9e3779b97f4a7c15n;
const SPLITMIX_MUL1 = 0xbf58476d1ce4e5b9n;
const SPLITMIX_MUL2 = 0x94d049bb133111ebn;
const MASK_64 = (1n << 64n) - 1n;

const GPUBUFFER_STORAGE = 0x0080;
const GPUBUFFER_UNIFORM = 0x0040;
const GPUBUFFER_COPY_SRC = 0x0004;
const GPUBUFFER_COPY_DST = 0x0008;
const GPUBUFFER_MAP_READ = 0x0001;
const GPUMAP_READ = 0x0001;

const PARAMS_STRUCT_WGSL = /* wgsl */ `
struct Params {
  n: u32,
  d: u32,
  k: u32,
  slices: u32,
  assignGridX: u32,
  metric: u32,
  dotSafe: u32,
  _p1: u32,
};`;

const CENTROID_NORMS_WGSL = /* wgsl */ `${PARAMS_STRUCT_WGSL}
@group(0) @binding(0) var<storage, read> centroids: array<f32>;
@group(0) @binding(1) var<storage, read_write> cHalfNorm: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
var<workgroup> sReduce: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
  let lid = local_id.x;
  let c = wg_id.x;
  let base = c * params.d;
  var sqAcc: f32 = 0.0;
  for (var dim: u32 = lid; dim < params.d; dim = dim + 64u) {
    let v = centroids[base + dim];
    sqAcc = fma(v, v, sqAcc);
  }
  sReduce[lid] = sqAcc;
  workgroupBarrier();
  for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
    if (lid < stride) { sReduce[lid] = sReduce[lid] + sReduce[lid + stride]; }
    workgroupBarrier();
  }
  if (lid == 0u) { cHalfNorm[c] = 0.5 * sReduce[0]; }
}`;

const FUSED_STEP_WGSL = /* wgsl */ `${PARAMS_STRUCT_WGSL}
@group(0) @binding(0) var<storage, read> points: array<f32>;
@group(0) @binding(1) var<storage, read> centroids: array<f32>;
@group(0) @binding(2) var<storage, read_write> partialSums: array<f32>;
@group(0) @binding(3) var<storage, read_write> partialCounts: array<u32>;
@group(0) @binding(4) var<uniform> params: Params;
var<workgroup> xTile: array<f32, 2080>;
var<workgroup> cTile: array<f32, 1024>;
var<workgroup> cHalfNorm: array<f32, 32>;
var<workgroup> sAssign: array<u32, 64>;
var<workgroup> localCounts: array<atomic<u32>, 32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
  let lid = local_id.x;
  let slice = wg_id.x;
  let isCosine = params.metric == 1u;
  let useDot = isCosine || (params.dotSafe == 1u);
  let slicePts = (params.n + params.slices - 1u) / params.slices;
  let pStart = min(slice * slicePts, params.n);
  let pEnd = min(pStart + slicePts, params.n);
  let sumBase = slice * params.k * params.d;
  let cntBase = slice * params.k;

  let cTotal = params.k * params.d;
  for (var flat: u32 = lid; flat < cTotal; flat = flat + 64u) {
    let tk = flat / params.d;
    let td = flat - tk * params.d;
    cTile[tk * 32u + td] = centroids[flat];
  }
  if (lid < 32u) { atomicStore(&localCounts[lid], 0u); }
  workgroupBarrier();

  if (lid < params.k) {
    var ns: f32 = 0.0;
    for (var td: u32 = 0u; td < params.d; td = td + 1u) {
      let cv = cTile[lid * 32u + td];
      ns = fma(cv, cv, ns);
    }
    cHalfNorm[lid] = 0.5 * ns;
  }
  var localSum: array<f32, 32>;
  for (var tk: u32 = 0u; tk < 32u; tk = tk + 1u) { localSum[tk] = 0.0; }
  workgroupBarrier();

  for (var p0: u32 = pStart; p0 < pEnd; p0 = p0 + 64u) {
    let chunkLen = min(64u, pEnd - p0);
    let total = chunkLen * params.d;
    for (var flat: u32 = lid; flat < total; flat = flat + 64u) {
      let tp = flat / params.d;
      let td = flat - tp * params.d;
      xTile[td * 65u + tp] = points[(p0 + tp) * params.d + td];
    }
    workgroupBarrier();

    if (lid < chunkLen) {
      var bestIdx: u32 = 0u;
      var bestScore: f32 = select(3.4028234663852886e+38, -3.4028234663852886e+38, isCosine);
      for (var tk: u32 = 0u; tk < params.k; tk = tk + 1u) {
        var acc: f32 = 0.0;
        let cBase = tk * 32u;
        for (var td: u32 = 0u; td < params.d; td = td + 1u) {
          let xv = xTile[td * 65u + lid];
          let cv = cTile[cBase + td];
          if (useDot) {
            acc = fma(xv, cv, acc);
          } else {
            let diff = xv - cv;
            acc = fma(diff, diff, acc);
          }
        }
        let score = select(select(acc, cHalfNorm[tk] - acc, useDot), acc, isCosine);
        let better = select((score < bestScore), (score > bestScore), isCosine);
        if (better) { bestScore = score; bestIdx = tk; }
      }
      sAssign[lid] = bestIdx;
      atomicAdd(&localCounts[bestIdx], 1u);
    }
    workgroupBarrier();

    if (lid < params.d) {
      let rowBase = lid * 65u;
      for (var i: u32 = 0u; i < chunkLen; i = i + 1u) {
        let c = sAssign[i];
        localSum[c] = localSum[c] + xTile[rowBase + i];
      }
    }
    workgroupBarrier();
  }

  if (lid < params.d) {
    for (var tk: u32 = 0u; tk < params.k; tk = tk + 1u) {
      partialSums[sumBase + tk * params.d + lid] = localSum[tk];
    }
  }
  if (lid < params.k) {
    partialCounts[cntBase + lid] = atomicLoad(&localCounts[lid]);
  }
}`;

const ASSIGN_TILED_WGSL = /* wgsl */ `${PARAMS_STRUCT_WGSL}
@group(0) @binding(0) var<storage, read> points: array<f32>;
@group(0) @binding(1) var<storage, read> centroids: array<f32>;
@group(0) @binding(2) var<storage, read_write> assignments: array<u32>;
@group(0) @binding(3) var<storage, read_write> pointDists: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var<storage, read> cHalfNorm: array<f32>;
var<workgroup> xTile: array<f32, 1024>;
var<workgroup> cTile: array<f32, 512>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
  let lid = local_id.x;
  let p0 = (wg_id.y * params.assignGridX + wg_id.x) * 64u;
  let p = p0 + lid;
  let isCosine = params.metric == 1u;
  let useDot = isCosine || (params.dotSafe == 1u);
  var bestIdx: u32 = 0u;
  var bestScore: f32 = select(3.4028234663852886e+38, -3.4028234663852886e+38, isCosine);

  for (var k0: u32 = 0u; k0 < params.k; k0 = k0 + 32u) {
    let kLen = min(32u, params.k - k0);
    var acc: array<f32, 32>;
    for (var tk: u32 = 0u; tk < 32u; tk = tk + 1u) { acc[tk] = 0.0; }

    for (var d0: u32 = 0u; d0 < params.d; d0 = d0 + 16u) {
      for (var t: u32 = 0u; t < 16u; t = t + 1u) {
        let flat = t * 64u + lid;
        let tp = flat >> 4u;
        let td = flat & 15u;
        let gp = p0 + tp;
        let gd = d0 + td;
        xTile[td * 64u + tp] = select(0.0, points[gp * params.d + gd], gp < params.n && gd < params.d);
      }
      for (var t: u32 = 0u; t < 8u; t = t + 1u) {
        let flat = t * 64u + lid;
        let tk = flat >> 4u;
        let td = flat & 15u;
        let gk = k0 + tk;
        let gd = d0 + td;
        cTile[tk * 16u + td] = select(0.0, centroids[gk * params.d + gd], gk < params.k && gd < params.d);
      }
      workgroupBarrier();
      if (p < params.n) {
        for (var td: u32 = 0u; td < 16u; td = td + 1u) {
          let xv = xTile[td * 64u + lid];
          for (var tk: u32 = 0u; tk < kLen; tk = tk + 1u) {
            let cv = cTile[tk * 16u + td];
            if (useDot) {
              acc[tk] = fma(xv, cv, acc[tk]);
            } else {
              let diff = xv - cv;
              acc[tk] = fma(diff, diff, acc[tk]);
            }
          }
        }
      }
      workgroupBarrier();
    }
    if (p < params.n) {
      for (var tk: u32 = 0u; tk < kLen; tk = tk + 1u) {
        let score = select(select(acc[tk], cHalfNorm[k0 + tk] - acc[tk], useDot), acc[tk], isCosine);
        let better = select((score < bestScore), (score > bestScore), isCosine);
        if (better) { bestScore = score; bestIdx = k0 + tk; }
      }
    }
  }
  if (p < params.n) {
    assignments[p] = bestIdx;
    pointDists[p] = select(bestScore, max(0.0, 1.0 - bestScore), isCosine);
  }
}`;

const REDUCE_PARTIAL_WGSL = /* wgsl */ `${PARAMS_STRUCT_WGSL}
@group(0) @binding(0) var<storage, read> points: array<f32>;
@group(0) @binding(1) var<storage, read> assignments: array<u32>;
@group(0) @binding(2) var<storage, read_write> partialSums: array<f32>;
@group(0) @binding(3) var<storage, read_write> partialCounts: array<u32>;
@group(0) @binding(4) var<uniform> params: Params;
var<workgroup> sAssign: array<u32, 64>;
var<workgroup> localCounts: array<atomic<u32>, 32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
  let lid = local_id.x;
  let slice = wg_id.x;
  let dim = wg_id.y * 64u + lid;
  let slicePts = (params.n + params.slices - 1u) / params.slices;
  let pStart = min(slice * slicePts, params.n);
  let pEnd = min(pStart + slicePts, params.n);
  let sumBase = slice * params.k * params.d;
  let cntBase = slice * params.k;

  for (var k0: u32 = 0u; k0 < params.k; k0 = k0 + 32u) {
    let kEnd = k0 + 32u;
    let kLen = min(32u, params.k - k0);
    var localSum: array<f32, 32>;
    for (var tk: u32 = 0u; tk < 32u; tk = tk + 1u) { localSum[tk] = 0.0; }
    if (wg_id.y == 0u && lid < 32u) { atomicStore(&localCounts[lid], 0u); }
    workgroupBarrier();

    for (var pBase: u32 = pStart; pBase < pEnd; pBase = pBase + 64u) {
      let chunkLen = min(64u, pEnd - pBase);
      if (lid < chunkLen) { sAssign[lid] = assignments[pBase + lid]; }
      workgroupBarrier();
      if (wg_id.y == 0u && lid < chunkLen) {
        let ac = sAssign[lid];
        if (ac >= k0 && ac < kEnd) { atomicAdd(&localCounts[ac - k0], 1u); }
      }
      if (dim < params.d) {
        for (var i: u32 = 0u; i < chunkLen; i = i + 1u) {
          let c = sAssign[i];
          if (c >= k0 && c < kEnd) {
            localSum[c - k0] = localSum[c - k0] + points[(pBase + i) * params.d + dim];
          }
        }
      }
      workgroupBarrier();
    }
    if (dim < params.d) {
      for (var tk: u32 = 0u; tk < kLen; tk = tk + 1u) {
        partialSums[sumBase + (k0 + tk) * params.d + dim] = localSum[tk];
      }
    }
    if (wg_id.y == 0u && lid < kLen) {
      partialCounts[cntBase + k0 + lid] = atomicLoad(&localCounts[lid]);
    }
    workgroupBarrier();
  }
}`;

const FINALIZE_CENTROIDS_WGSL = /* wgsl */ `${PARAMS_STRUCT_WGSL}
@group(0) @binding(0) var<storage, read_write> centroids: array<f32>;
@group(0) @binding(1) var<storage, read> partialSums: array<f32>;
@group(0) @binding(2) var<storage, read> partialCounts: array<u32>;
@group(0) @binding(3) var<storage, read_write> clusterCounts: array<u32>;
@group(0) @binding(4) var<storage, read_write> wgMoved: array<f32>;
@group(0) @binding(5) var<storage, read_write> rawCentroids: array<f32>;
@group(0) @binding(6) var<uniform> params: Params;
var<workgroup> wgCount: u32;
var<workgroup> sDelta: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
  let lid = local_id.x;
  let dimChunk = wg_id.x;
  let c = wg_id.y;
  let dim = dimChunk * 64u + lid;
  let isCosine = params.metric == 1u;

  if (lid == 0u) {
    var cnt: u32 = 0u;
    for (var s: u32 = 0u; s < params.slices; s = s + 1u) { cnt = cnt + partialCounts[s * params.k + c]; }
    wgCount = cnt;
    if (dimChunk == 0u) { clusterCounts[c] = cnt; }
  }
  workgroupBarrier();

  let cnt = wgCount;
  var deltaSq: f32 = 0.0;
  if (dim < params.d) {
    let idx = c * params.d + dim;
    let oldVal = centroids[idx];
    if (cnt > 0u) {
      var sum: f32 = 0.0;
      for (var s: u32 = 0u; s < params.slices; s = s + 1u) { sum = sum + partialSums[(s * params.k + c) * params.d + dim]; }
      let newVal = sum / f32(cnt);
      if (isCosine) { rawCentroids[idx] = newVal; }
      else { centroids[idx] = newVal; let diff = newVal - oldVal; deltaSq = diff * diff; }
    } else if (isCosine) { rawCentroids[idx] = oldVal; }
  }
  if (!isCosine) {
    sDelta[lid] = deltaSq;
    workgroupBarrier();
    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
      if (lid < stride) { sDelta[lid] = sDelta[lid] + sDelta[lid + stride]; }
      workgroupBarrier();
    }
    if (lid == 0u) { wgMoved[c * ((params.d + 63u) / 64u) + dimChunk] = sDelta[0]; }
  }
}`;

const NORMALIZE_CENTROIDS_WGSL = /* wgsl */ `${PARAMS_STRUCT_WGSL}
@group(0) @binding(0) var<storage, read_write> centroids: array<f32>;
@group(0) @binding(1) var<storage, read> rawCentroids: array<f32>;
@group(0) @binding(2) var<storage, read_write> wgMoved: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
var<workgroup> sReduce: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
  let lid = local_id.x;
  let c = wg_id.x;
  let base = c * params.d;
  var sqAcc: f32 = 0.0;
  for (var dim: u32 = lid; dim < params.d; dim = dim + 64u) {
    let v = rawCentroids[base + dim];
    sqAcc = sqAcc + v * v;
  }
  sReduce[lid] = sqAcc;
  workgroupBarrier();
  for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
    if (lid < stride) { sReduce[lid] = sReduce[lid] + sReduce[lid + stride]; }
    workgroupBarrier();
  }
  let normSq = sReduce[0];
  let invNorm = select(0.0, inverseSqrt(normSq), normSq > 0.0);
  workgroupBarrier();

  var deltaAcc: f32 = 0.0;
  for (var dim: u32 = lid; dim < params.d; dim = dim + 64u) {
    let idx = base + dim;
    let oldVal = centroids[idx];
    let newVal = select(0.0, rawCentroids[idx] * invNorm, normSq > 0.0);
    centroids[idx] = newVal;
    let diff = newVal - oldVal;
    deltaAcc = deltaAcc + diff * diff;
  }
  sReduce[lid] = deltaAcc;
  workgroupBarrier();
  for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
    if (lid < stride) { sReduce[lid] = sReduce[lid] + sReduce[lid + stride]; }
    workgroupBarrier();
  }
  if (lid == 0u) { wgMoved[c] = sReduce[0]; }
}`;

const SUM_SCALARS_WGSL = /* wgsl */ `
struct SumParams { count: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> params: SumParams;
var<workgroup> sSum: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) local_id: vec3<u32>) {
  let lid = local_id.x;
  var acc: f32 = 0.0;
  for (var i: u32 = lid; i < params.count; i = i + 64u) { acc = acc + input[i]; }
  sSum[lid] = acc;
  workgroupBarrier();
  for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
    if (lid < stride) { sSum[lid] = sSum[lid] + sSum[lid + stride]; }
    workgroupBarrier();
  }
  if (lid == 0u) { output[0] = sSum[0]; }
}`;

let cachedDevice = null;
let pendingDevicePromise = null;
const pipelineCache = new WeakMap();

export async function isWebGpuSupported() {
  if (cachedDevice) return true;
  if (typeof navigator === "undefined" || !navigator.gpu) return false;
  try {
    return Boolean(await navigator.gpu.requestAdapter());
  } catch {
    return false;
  }
}

export async function getGpuDevice() {
  if (cachedDevice) return cachedDevice;
  if (pendingDevicePromise) return pendingDevicePromise;
  if (typeof navigator === "undefined" || !navigator.gpu) return null;

  pendingDevicePromise = (async () => {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) return null;
      const requiredLimits = {};
      for (const key of ["maxStorageBufferBindingSize", "maxBufferSize"]) {
        if (typeof adapter.limits?.[key] === "number") requiredLimits[key] = adapter.limits[key];
      }
      let device;
      try {
        device = await adapter.requestDevice({ requiredLimits });
      } catch {
        device = await adapter.requestDevice();
      }
      if (!device) return null;
      cachedDevice = device;
      device.lost?.then?.(() => {
        if (cachedDevice === device) cachedDevice = null;
      });
      return device;
    } catch {
      return null;
    } finally {
      pendingDevicePromise = null;
    }
  })();
  return pendingDevicePromise;
}

export function releaseGpuDevice() {
  const device = cachedDevice;
  cachedDevice = null;
  try {
    device?.destroy?.();
  } catch {
    // Ignore already-destroyed devices.
  }
}

function getPipelines(device) {
  let cached = pipelineCache.get(device);
  if (cached) return cached;
  const make = (label, code) =>
    device.createComputePipeline({
      label,
      layout: "auto",
      compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
    });
  cached = {
    assign: make("kmeans_assign_tiled", ASSIGN_TILED_WGSL),
    fusedStep: make("kmeans_fused_step", FUSED_STEP_WGSL),
    centroidNorms: make("kmeans_centroid_norms", CENTROID_NORMS_WGSL),
    reduce: make("kmeans_reduce_partial", REDUCE_PARTIAL_WGSL),
    finalize: make("kmeans_finalize_centroids", FINALIZE_CENTROIDS_WGSL),
    normalize: make("kmeans_normalize_centroids", NORMALIZE_CENTROIDS_WGSL),
    sumScalars: make("kmeans_sum_scalars", SUM_SCALARS_WGSL),
  };
  pipelineCache.set(device, cached);
  return cached;
}

function makeSeededRng(seed) {
  let state = (BigInt(seed >>> 0) ^ SPLITMIX_GAMMA) & MASK_64;
  return () => {
    state = (state + SPLITMIX_GAMMA) & MASK_64;
    let m = state;
    m = ((m ^ (m >> 30n)) * SPLITMIX_MUL1) & MASK_64;
    m = ((m ^ (m >> 27n)) * SPLITMIX_MUL2) & MASK_64;
    m = (m ^ (m >> 31n)) & MASK_64;
    return Number(m >> 11n) * (1 / 9_007_199_254_740_992);
  };
}

function isAllFiniteF32(array) {
  const bits = new Uint32Array(array.buffer, array.byteOffset, array.length);
  for (let i = 0; i < bits.length; i += 1) {
    if ((bits[i] & 0x7f800000) === 0x7f800000) return false;
  }
  return true;
}

function isDotSafeF32(data, dimensions) {
  const pointCount = data.length / dimensions;
  if (pointCount === 0 || dimensions === 0) return false;
  const sampleCount = Math.min(pointCount, 1024);
  const step = Math.max(1, Math.floor(pointCount / sampleCount));
  const mean = new Float64Array(dimensions);
  let sumNormSq = 0;
  let maxNormSq = 0;
  let seen = 0;
  for (let i = 0; i < pointCount && seen < sampleCount; i += step) {
    const base = i * dimensions;
    let ns = 0;
    for (let d = 0; d < dimensions; d += 1) {
      const x = data[base + d];
      ns += x * x;
      mean[d] += x;
    }
    sumNormSq += ns;
    if (ns > maxNormSq) maxNormSq = ns;
    seen += 1;
  }
  if (!(maxNormSq >= 1e-30 && maxNormSq <= 1e30)) return false;
  const inv = 1 / seen;
  for (let d = 0; d < dimensions; d += 1) mean[d] *= inv;
  let spreadSq = 0;
  seen = 0;
  for (let i = 0; i < pointCount && seen < sampleCount; i += step) {
    const base = i * dimensions;
    for (let d = 0; d < dimensions; d += 1) {
      const diff = data[base + d] - mean[d];
      spreadSq += diff * diff;
    }
    seen += 1;
  }
  return spreadSq > 0 && sumNormSq <= 16 * spreadSq;
}

function normalizeRowsF32(source, dimensions) {
  const out = new Float32Array(source.length);
  for (let p = 0; p < source.length / dimensions; p += 1) {
    const base = p * dimensions;
    let normSq = 0;
    for (let d = 0; d < dimensions; d += 1) normSq += source[base + d] * source[base + d];
    if (normSq > 0) {
      const inv = 1 / Math.sqrt(normSq);
      for (let d = 0; d < dimensions; d += 1) out[base + d] = source[base + d] * inv;
    }
  }
  return out;
}

function computeCountsAndInertia(data, centroids, idxs, k, dimensions, metric) {
  const counts = new Uint32Array(k);
  let inertia = 0;
  for (let p = 0; p < idxs.length; p += 1) {
    const c = idxs[p];
    counts[c] += 1;
    const po = p * dimensions;
    const co = c * dimensions;
    if (metric === "cosine") {
      let dot = 0;
      for (let d = 0; d < dimensions; d += 1) dot += data[po + d] * centroids[co + d];
      inertia += Math.max(0, 1 - dot);
    } else {
      for (let d = 0; d < dimensions; d += 1) {
        const diff = data[po + d] - centroids[co + d];
        inertia += diff * diff;
      }
    }
  }
  return { counts, inertia };
}

function pickInitialCentroids(data, dimensions, pointCount, k, seed) {
  const nextRand = seed !== null && seed !== undefined ? makeSeededRng(seed) : Math.random;
  const distinct = Math.min(k, pointCount);
  const chosen = [];
  for (let i = 0; i < distinct; i += 1) {
    let candidate = 0;
    for (let attempt = 0; attempt < MAX_DRAWS_PER_PICK; attempt += 1) {
      candidate = Math.min(pointCount - 1, Math.floor(nextRand() * pointCount));
      const a = candidate * dimensions;
      const dup = chosen.some((prev) => {
        const b = prev * dimensions;
        for (let d = 0; d < dimensions; d += 1) if (data[a + d] !== data[b + d]) return false;
        return true;
      });
      if (!dup) break;
    }
    chosen.push(candidate);
  }
  while (chosen.length < k) chosen.push(chosen[chosen.length - 1]);
  const centroids = new Float32Array(k * dimensions);
  for (let j = 0; j < k; j += 1) {
    centroids.set(data.subarray(chosen[j] * dimensions, (chosen[j] + 1) * dimensions), j * dimensions);
  }
  return centroids;
}

function make2dGrid(totalWorkgroups, maxDim) {
  if (totalWorkgroups <= maxDim) return [Math.max(1, totalWorkgroups), 1];
  const x = Math.min(maxDim, Math.ceil(Math.sqrt(totalWorkgroups)));
  return [x, Math.ceil(totalWorkgroups / x)];
}

function makeEmptyResult(k, dimensions) {
  return {
    it: 0,
    k,
    dimensions,
    centroids: new Float32Array(0),
    idxs: new Uint32Array(0),
    counts: new Uint32Array(k),
    inertia: 0,
    backend: "wasm-cpu",
  };
}

function validateDataBuffer(data, dimensions, skipValidation) {
  if (!(data instanceof Float32Array)) throw new TypeError("Error: data must be a Float32Array.");
  if (!Number.isInteger(dimensions) || dimensions < 1) {
    throw new RangeError("Error: dimensions must be an integer greater than or equal to 1.");
  }
  if (data.length % dimensions !== 0) {
    throw new RangeError("Error: The length of data must be a multiple of dimensions.");
  }
  if (!skipValidation && !isAllFiniteF32(data)) {
    throw new RangeError("Error: Data points must contain only finite numbers.");
  }
}

function validateRunOptions(k, dimensions, options) {
  if (!Number.isInteger(k) || k < 2) throw new RangeError("Error: k must be an integer greater than or equal to 2.");
  const maxIter = options.maxIter ?? DEFAULT_MAX_ITER;
  if (!Number.isInteger(maxIter) || maxIter < 1) {
    throw new RangeError("Error: maxIter must be an integer greater than or equal to 1.");
  }
  const convergenceThreshold =
    options.convergenceThreshold === undefined || options.convergenceThreshold === null
      ? DEFAULT_CONVERGENCE_THRESHOLD
      : options.convergenceThreshold;
  if (!Number.isFinite(convergenceThreshold) || convergenceThreshold < 0) {
    throw new RangeError("Error: convergenceThreshold must be finite and non-negative.");
  }
  const checkEvery = options.checkEvery ?? DEFAULT_CHECK_EVERY;
  if (!Number.isInteger(checkEvery) || checkEvery < 1) {
    throw new RangeError("Error: checkEvery must be an integer greater than or equal to 1.");
  }
  if (options.seed !== undefined && options.seed !== null && !Number.isFinite(options.seed)) {
    throw new RangeError("Error: seed must be a finite number.");
  }
  const minWorkForGpu = options.minWorkForGpu ?? DEFAULT_MIN_WORK_FOR_GPU;
  if (!Number.isFinite(minWorkForGpu) || minWorkForGpu < 0) {
    throw new RangeError("Error: minWorkForGpu must be finite and non-negative.");
  }
  const cpuFallbackSolver = options.cpuFallbackSolver ?? "kmeans";
  if (cpuFallbackSolver !== "kmeans" && cpuFallbackSolver !== "emeans") {
    throw new RangeError('Error: cpuFallbackSolver must be "kmeans" or "emeans".');
  }
  const metric = options.metric ?? "euclidean";
  if (metric !== "euclidean" && metric !== "cosine") {
    throw new RangeError('Error: metric must be "euclidean" or "cosine".');
  }
  const skipValidation = Boolean(options.skipValidation);
  let initialCentroids = null;
  if (options.initialCentroids !== undefined) {
    if (!(options.initialCentroids instanceof Float32Array)) {
      throw new TypeError("Error: initialCentroids must be a Float32Array.");
    }
    if (options.initialCentroids.length !== k * dimensions) {
      throw new RangeError("Error: initialCentroids length must equal k * dimensions.");
    }
    if (!skipValidation && !isAllFiniteF32(options.initialCentroids)) {
      throw new RangeError("Error: initialCentroids must contain only finite numbers.");
    }
    initialCentroids =
      metric === "cosine"
        ? normalizeRowsF32(options.initialCentroids, dimensions)
        : new Float32Array(options.initialCentroids);
  }
  return {
    maxIter,
    convergenceThreshold,
    checkEvery,
    seed: options.seed === undefined || options.seed === null ? null : options.seed >>> 0,
    fallbackToCpu: options.fallbackToCpu ?? true,
    minWorkForGpu,
    cpuFallbackSolver,
    metric,
    skipValidation,
    initialCentroids,
    callerDevice: options.device ?? null,
  };
}

function getEffectiveBufferLimit(device) {
  const maxStorageBinding = device.limits?.maxStorageBufferBindingSize ?? 134_217_728;
  return Math.min(maxStorageBinding, device.limits?.maxBufferSize ?? maxStorageBinding);
}

async function runCpuFallback(loadCpuFallback, data, dimensions, k, opts) {
  const cpu = await loadCpuFallback();
  const useEmeans = opts.cpuFallbackSolver === "emeans";
  const result =
    opts.metric === "cosine"
      ? useEmeans
        ? cpu.emeans_cosine_f32(data, dimensions, k, Math.min(opts.maxIter, 5), null, opts.seed)
        : cpu.kmeans_cosine_f32(data, dimensions, k, opts.maxIter, opts.convergenceThreshold, opts.seed)
      : useEmeans
        ? cpu.emeans_f32(data, dimensions, k, Math.min(opts.maxIter, 5), null, opts.seed)
        : cpu.kmeans_f32(data, dimensions, k, opts.maxIter, opts.convergenceThreshold, opts.seed);
  const evalData = opts.metric === "cosine" ? normalizeRowsF32(data, dimensions) : data;
  return {
    ...result,
    ...computeCountsAndInertia(evalData, result.centroids, result.idxs, k, dimensions, opts.metric),
    backend: "wasm-cpu",
  };
}

async function runOnGpuWithPointsBuf({
  device,
  pointsBuf,
  initDataForSeeds,
  dimensions,
  pointCount,
  k,
  opts,
}) {
  const isCosine = opts.metric === "cosine";
  const useFused = dimensions <= 32 && k <= 32;
  const maxBufferLimit = getEffectiveBufferLimit(device);
  const maxWorkgroupsPerDim = Math.min(
    MAX_WORKGROUPS_PER_DIM,
    device.limits?.maxComputeWorkgroupsPerDimension ?? MAX_WORKGROUPS_PER_DIM,
  );
  const centroidsBytes = Math.max(4, k * dimensions * 4);
  const assignBytes = Math.max(4, pointCount * 4);
  const clusterCountsBytes = Math.max(4, k * 4);
  const maxPartialBytes = Math.min(32 * 1024 * 1024, Math.floor(maxBufferLimit / 2));
  const maxSlicesByMem = Math.floor(maxPartialBytes / centroidsBytes);
  const slices = useFused
    ? Math.max(1, Math.min(128, Math.max(1, Math.ceil(pointCount / 256)), maxSlicesByMem))
    : Math.max(1, Math.min(64, Math.max(1, Math.ceil(pointCount / 512)), maxSlicesByMem));
  const dimGridX = Math.max(1, Math.ceil(dimensions / 64));
  const numMovedWg = isCosine ? k : dimGridX * k;
  const [assignGridX, assignGridY] = make2dGrid(Math.max(1, Math.ceil(pointCount / 64)), maxWorkgroupsPerDim);

  if (
    centroidsBytes > maxBufferLimit ||
    assignBytes > maxBufferLimit ||
    maxSlicesByMem < 1 ||
    assignGridY > maxWorkgroupsPerDim ||
    dimGridX > maxWorkgroupsPerDim ||
    k > maxWorkgroupsPerDim
  ) {
    return null;
  }

  const pipelines = getPipelines(device);
  const resources = [];
  const buf = (size, usage) => {
    const b = device.createBuffer({ size, usage });
    resources.push(b);
    return b;
  };
  const uniform = (words) => {
    const b = buf(words.byteLength, GPUBUFFER_UNIFORM | GPUBUFFER_COPY_DST);
    device.queue.writeBuffer(b, 0, words);
    return b;
  };
  const bind = (pipeline, buffers) =>
    device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });

  try {
    const initCentroids =
      opts.initialCentroids ?? pickInitialCentroids(initDataForSeeds, dimensions, pointCount, k, opts.seed);
    const dotSafe =
      !isCosine && isDotSafeF32(initDataForSeeds, dimensions) && isDotSafeF32(initCentroids, dimensions);
    const centroidsBuf = buf(centroidsBytes, GPUBUFFER_STORAGE | GPUBUFFER_COPY_SRC | GPUBUFFER_COPY_DST);
    device.queue.writeBuffer(centroidsBuf, 0, initCentroids);
    const cHalfNormBuf = buf(clusterCountsBytes, GPUBUFFER_STORAGE | GPUBUFFER_COPY_DST);
    if (dotSafe) {
      const initHalfNorms = new Float32Array(k);
      for (let c = 0; c < k; c += 1) {
        let ns = 0;
        const base = c * dimensions;
        for (let d = 0; d < dimensions; d += 1) {
          const v = initCentroids[base + d];
          ns += v * v;
        }
        initHalfNorms[c] = 0.5 * ns;
      }
      device.queue.writeBuffer(cHalfNormBuf, 0, initHalfNorms);
    }
    const rawCentroidsBuf = buf(isCosine ? centroidsBytes : 4, GPUBUFFER_STORAGE);
    const assignBuf = buf(assignBytes, GPUBUFFER_STORAGE | GPUBUFFER_COPY_SRC);
    const pointDistsBuf = buf(assignBytes, GPUBUFFER_STORAGE);
    const partialSumsBuf = buf(Math.max(4, slices * k * dimensions * 4), GPUBUFFER_STORAGE);
    const partialCountsBuf = buf(Math.max(4, slices * k * 4), GPUBUFFER_STORAGE);
    const clusterCountsBuf = buf(clusterCountsBytes, GPUBUFFER_STORAGE | GPUBUFFER_COPY_SRC);
    const wgMovedBuf = buf(Math.max(4, numMovedWg * 4), GPUBUFFER_STORAGE);
    const totalMovedBuf = buf(4, GPUBUFFER_STORAGE | GPUBUFFER_COPY_SRC);
    const totalInertiaBuf = buf(4, GPUBUFFER_STORAGE | GPUBUFFER_COPY_SRC);
    const paramsBuf = uniform(
      new Uint32Array([pointCount, dimensions, k, slices, assignGridX, isCosine ? 1 : 0, dotSafe ? 1 : 0, 0]),
    );
    const finalParamsBuf = dotSafe
      ? uniform(new Uint32Array([pointCount, dimensions, k, slices, assignGridX, isCosine ? 1 : 0, 0, 0]))
      : paramsBuf;
    const sumMovedParamsBuf = uniform(new Uint32Array([numMovedWg, 0, 0, 0]));
    const sumInertiaParamsBuf = uniform(new Uint32Array([pointCount, 0, 0, 0]));
    const centroidsReadBuf = buf(centroidsBytes, GPUBUFFER_COPY_DST | GPUBUFFER_MAP_READ);
    const assignReadBuf = buf(assignBytes, GPUBUFFER_COPY_DST | GPUBUFFER_MAP_READ);
    const inertiaReadBuf = buf(4, GPUBUFFER_COPY_DST | GPUBUFFER_MAP_READ);
    const movedReadBuf = opts.convergenceThreshold > 0 ? buf(4, GPUBUFFER_COPY_DST | GPUBUFFER_MAP_READ) : null;

    const assignBind = bind(pipelines.assign, [
      pointsBuf, centroidsBuf, assignBuf, pointDistsBuf, paramsBuf, cHalfNormBuf,
    ]);
    const finalAssignBind = dotSafe
      ? bind(pipelines.assign, [pointsBuf, centroidsBuf, assignBuf, pointDistsBuf, finalParamsBuf, cHalfNormBuf])
      : assignBind;
    const fusedBind = useFused
      ? bind(pipelines.fusedStep, [pointsBuf, centroidsBuf, partialSumsBuf, partialCountsBuf, paramsBuf])
      : null;
    const centroidNormsBind =
      !useFused && dotSafe ? bind(pipelines.centroidNorms, [centroidsBuf, cHalfNormBuf, paramsBuf]) : null;
    const reduceBind = bind(pipelines.reduce, [pointsBuf, assignBuf, partialSumsBuf, partialCountsBuf, paramsBuf]);
    const finalizeBind = bind(pipelines.finalize, [
      centroidsBuf, partialSumsBuf, partialCountsBuf, clusterCountsBuf, wgMovedBuf, rawCentroidsBuf, paramsBuf,
    ]);
    const normalizeBind = isCosine
      ? bind(pipelines.normalize, [centroidsBuf, rawCentroidsBuf, wgMovedBuf, paramsBuf])
      : null;
    const sumMovedBind = bind(pipelines.sumScalars, [wgMovedBuf, totalMovedBuf, sumMovedParamsBuf]);
    const sumInertiaBind = bind(pipelines.sumScalars, [pointDistsBuf, totalInertiaBuf, sumInertiaParamsBuf]);

    let completedIters = 0;
    while (completedIters < opts.maxIter) {
      const cap = opts.convergenceThreshold > 0 ? Math.min(opts.checkEvery, MAX_ITERS_PER_SUBMIT) : MAX_ITERS_PER_SUBMIT;
      const step = Math.min(cap, opts.maxIter - completedIters);
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      for (let i = 0; i < step; i += 1) {
        if (fusedBind) {
          pass.setPipeline(pipelines.fusedStep);
          pass.setBindGroup(0, fusedBind);
          pass.dispatchWorkgroups(slices, 1, 1);
        } else {
          pass.setPipeline(pipelines.assign);
          pass.setBindGroup(0, assignBind);
          pass.dispatchWorkgroups(assignGridX, assignGridY, 1);
          pass.setPipeline(pipelines.reduce);
          pass.setBindGroup(0, reduceBind);
          pass.dispatchWorkgroups(slices, dimGridX, 1);
        }
        pass.setPipeline(pipelines.finalize);
        pass.setBindGroup(0, finalizeBind);
        pass.dispatchWorkgroups(dimGridX, k, 1);
        if (normalizeBind) {
          pass.setPipeline(pipelines.normalize);
          pass.setBindGroup(0, normalizeBind);
          pass.dispatchWorkgroups(k, 1, 1);
        } else if (centroidNormsBind) {
          pass.setPipeline(pipelines.centroidNorms);
          pass.setBindGroup(0, centroidNormsBind);
          pass.dispatchWorkgroups(k, 1, 1);
        }
      }
      if (movedReadBuf) {
        pass.setPipeline(pipelines.sumScalars);
        pass.setBindGroup(0, sumMovedBind);
        pass.dispatchWorkgroups(1, 1, 1);
      }
      pass.end();
      if (movedReadBuf) encoder.copyBufferToBuffer(totalMovedBuf, 0, movedReadBuf, 0, 4);
      device.queue.submit([encoder.finish()]);
      completedIters += step;

      if (movedReadBuf) {
        await movedReadBuf.mapAsync(GPUMAP_READ);
        let movedSq;
        try {
          movedSq = new Float32Array(movedReadBuf.getMappedRange())[0];
        } finally {
          movedReadBuf.unmap();
        }
        if (movedSq < opts.convergenceThreshold) break;
      }
    }

    // Re-assign against the final centroids using exact cancellation-free L2 squared distance
    // so idxs, counts, and inertia always match them even when finishing at maxIter.
    const readEncoder = device.createCommandEncoder();
    const finalPass = readEncoder.beginComputePass();
    finalPass.setPipeline(pipelines.assign);
    finalPass.setBindGroup(0, finalAssignBind);
    finalPass.dispatchWorkgroups(assignGridX, assignGridY, 1);
    finalPass.setPipeline(pipelines.sumScalars);
    finalPass.setBindGroup(0, sumInertiaBind);
    finalPass.dispatchWorkgroups(1, 1, 1);
    finalPass.end();
    readEncoder.copyBufferToBuffer(centroidsBuf, 0, centroidsReadBuf, 0, centroidsBytes);
    readEncoder.copyBufferToBuffer(assignBuf, 0, assignReadBuf, 0, assignBytes);
    readEncoder.copyBufferToBuffer(totalInertiaBuf, 0, inertiaReadBuf, 0, 4);
    device.queue.submit([readEncoder.finish()]);

    await Promise.all([
      centroidsReadBuf.mapAsync(GPUMAP_READ),
      assignReadBuf.mapAsync(GPUMAP_READ),
      inertiaReadBuf.mapAsync(GPUMAP_READ),
    ]);
    const centroids = new Float32Array(centroidsReadBuf.getMappedRange().slice(0));
    const idxs = new Uint32Array(assignReadBuf.getMappedRange().slice(0));
    const inertia = new Float32Array(inertiaReadBuf.getMappedRange())[0];
    centroidsReadBuf.unmap();
    assignReadBuf.unmap();
    inertiaReadBuf.unmap();

    const counts = new Uint32Array(k);
    for (let i = 0; i < idxs.length; i += 1) {
      counts[idxs[i]] += 1;
    }

    return { it: completedIters, k, dimensions, centroids, idxs, counts, inertia, backend: "webgpu" };
  } finally {
    for (const b of resources) b?.destroy?.();
  }
}

export async function kmeansF32GpuImpl(data, dimensions, k, options = {}, loadCpuFallback) {
  const opts = validateRunOptions(k, dimensions, options);
  validateDataBuffer(data, dimensions, opts.skipValidation);
  const pointCount = data.length / dimensions;
  if (pointCount === 0) return makeEmptyResult(k, dimensions);

  const fallback = () => runCpuFallback(loadCpuFallback, data, dimensions, k, opts);
  const work = pointCount * dimensions * k;
  if (opts.fallbackToCpu && !opts.callerDevice && !opts.initialCentroids && work < opts.minWorkForGpu) {
    return fallback();
  }
  const device = opts.callerDevice ?? (await getGpuDevice());
  if (!device) {
    if (opts.fallbackToCpu) return fallback();
    throw new Error("WebGPU is not available in this environment.");
  }
  const pointsBytes = Math.max(4, data.byteLength);
  if (pointsBytes > getEffectiveBufferLimit(device)) {
    if (opts.fallbackToCpu) return fallback();
    throw new RangeError("Error: Input buffers exceed WebGPU device limits.");
  }

  const uploadData = opts.metric === "cosine" ? normalizeRowsF32(data, dimensions) : data;
  const pointsBuf = device.createBuffer({ size: pointsBytes, usage: GPUBUFFER_STORAGE | GPUBUFFER_COPY_DST });
  try {
    device.queue.writeBuffer(pointsBuf, 0, uploadData);
    const gpuResult = await runOnGpuWithPointsBuf({
      device,
      pointsBuf,
      initDataForSeeds: uploadData,
      dimensions,
      pointCount,
      k,
      opts,
    });
    if (gpuResult) return gpuResult;
  } finally {
    pointsBuf?.destroy?.();
  }
  if (opts.fallbackToCpu) return fallback();
  throw new RangeError("Error: Input or centroid buffers exceed WebGPU device limits.");
}

export async function createGpuDatasetImpl(data, dimensions, options = {}, loadCpuFallback) {
  const metric = options.metric ?? "euclidean";
  if (metric !== "euclidean" && metric !== "cosine") {
    throw new RangeError('Error: metric must be "euclidean" or "cosine".');
  }
  validateDataBuffer(data, dimensions, Boolean(options.skipValidation));
  const pointCount = data.length / dimensions;
  const preparedData = metric === "cosine" ? normalizeRowsF32(data, dimensions) : new Float32Array(data);
  const callerDevice = options.device ?? null;
  const device = pointCount > 0 ? (callerDevice ?? (await getGpuDevice())) : null;
  let pointsBuf = null;
  if (device && pointCount > 0 && Math.max(4, preparedData.byteLength) <= getEffectiveBufferLimit(device)) {
    pointsBuf = device.createBuffer({
      size: Math.max(4, preparedData.byteLength),
      usage: GPUBUFFER_STORAGE | GPUBUFFER_COPY_DST,
    });
    device.queue.writeBuffer(pointsBuf, 0, preparedData);
  }
  let disposed = false;
  return {
    dimensions,
    pointCount,
    metric,
    get onGpu() {
      return !disposed && pointsBuf !== null;
    },
    async kmeans(k, runOptions = {}) {
      if (disposed) throw new Error("Error: GPU dataset has been disposed.");
      const opts = validateRunOptions(k, dimensions, { ...runOptions, metric, skipValidation: true });
      if (pointCount === 0) return makeEmptyResult(k, dimensions);
      const work = pointCount * dimensions * k;
      const preferCpu =
        opts.fallbackToCpu &&
        !callerDevice &&
        !opts.callerDevice &&
        !opts.initialCentroids &&
        runOptions.minWorkForGpu !== undefined &&
        work < opts.minWorkForGpu;
      if (pointsBuf && device && !preferCpu) {
        const gpuResult = await runOnGpuWithPointsBuf({
          device,
          pointsBuf,
          initDataForSeeds: preparedData,
          dimensions,
          pointCount,
          k,
          opts,
        });
        if (gpuResult) return gpuResult;
      }
      if (opts.fallbackToCpu) return runCpuFallback(loadCpuFallback, preparedData, dimensions, k, opts);
      throw new Error("WebGPU is not available or dataset exceeds device limits.");
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      pointsBuf?.destroy?.();
      pointsBuf = null;
    },
  };
}
