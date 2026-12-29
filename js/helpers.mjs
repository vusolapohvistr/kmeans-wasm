function isImageDataLike(value) {
  return (
    value !== null &&
    typeof value === "object" &&
    typeof value.width === "number" &&
    typeof value.height === "number" &&
    (value.data instanceof Uint8Array || value.data instanceof Uint8ClampedArray)
  );
}

function dtypeOf(data) {
  if (data instanceof Uint8Array || data instanceof Uint8ClampedArray) return "u8";
  if (data instanceof Float32Array) return "f32";
  if (data instanceof Float64Array) return "f64";
  throw new TypeError("Error: Tensor data must be a Uint8Array, Uint8ClampedArray, Float32Array, or Float64Array.");
}

function checkShape(shape, length) {
  if (!Array.isArray(shape) || shape.length < 2) {
    throw new RangeError("Error: Tensor shape must be an array with rank >= 2.");
  }
  let product = 1;
  for (const dim of shape) {
    if (!Number.isInteger(dim) || dim < 0) {
      throw new RangeError("Error: Tensor shape entries must be non-negative integers.");
    }
    product *= dim;
  }
  if (product !== length) {
    throw new RangeError(`Error: Tensor shape [${shape.join(", ")}] has size ${product}, expected ${length}.`);
  }
  return Object.freeze([...shape]);
}

function toHex(r, g, b) {
  return `#${[r, g, b].map((c) => c.toString(16).padStart(2, "0")).join("")}`;
}

function makeImageData(bytes, width, height) {
  const data = new Uint8ClampedArray(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const copy = new Uint8ClampedArray(data);
  if (typeof ImageData === "function") {
    return new ImageData(copy, width, height);
  }
  return { data: copy, width, height, colorSpace: "srgb" };
}

function normalizeOptions(options = {}) {
  const colorSpace = options.colorSpace ?? "srgb";
  if (colorSpace !== "srgb" && colorSpace !== "oklab") {
    throw new RangeError('Error: colorSpace must be "srgb" or "oklab".');
  }
  const solver = options.solver ?? options.algorithm ?? "kmeans";
  if (solver !== "kmeans" && solver !== "emeans") {
    throw new RangeError('Error: algorithm/solver must be "kmeans" or "emeans".');
  }
  const metric = options.metric ?? "euclidean";
  if (metric !== "euclidean" && metric !== "cosine") {
    throw new RangeError('Error: metric must be "euclidean" or "cosine".');
  }
  return {
    colorSpace,
    solver,
    metric,
    maxIter: options.maxIter ?? 30,
    convergenceThreshold: options.convergenceThreshold ?? (colorSpace === "oklab" ? 1e-5 : 0.1),
    epochs: options.epochs ?? 5,
    batchSize: options.batchSize ?? null,
    seed: options.seed ?? null,
    dither: Boolean(options.dither),
  };
}

function countLabels(idxs, k) {
  const counts = new Float64Array(k);
  for (let i = 0; i < idxs.length; i += 1) {
    if (idxs[i] < k) {
      counts[idxs[i]] += 1;
    }
  }
  return counts;
}

function makeStreamingModel(wasm, Tensor, k, it, dims, centroidsData, idxs, counts, metric, baseTensor) {
  const centroids = new Tensor(centroidsData, [centroidsData.length / dims, dims]);
  return {
    k,
    it,
    centroids,
    idxs,
    counts,
    assign: (x) => x.assign(centroids),
    inertia: (x = baseTensor) => {
      if (!x) {
        throw new RangeError("Error: inertia() requires a Tensor argument after streaming update.");
      }
      return (x === baseTensor && metric === "cosine" ? baseTensor.normalize() : x).inertia(
        centroids,
        x === baseTensor && metric !== "cosine" ? idxs : undefined,
      );
    },
    update: (batch, updateOpts = {}) => {
      if (metric !== "euclidean" || centroids.dtype !== "f32") {
        throw new TypeError("Error: model.update() requires an f32 Euclidean model.");
      }
      const bTensor = batch instanceof Tensor ? batch : new Tensor(batch, [batch.length / dims, dims]);
      if (bTensor.dtype !== "f32" || bTensor.dims !== dims) {
        throw new RangeError(`Error: batch must be an f32 Tensor with dims=${dims}.`);
      }
      const alpha = updateOpts.alpha ?? 0.2;
      const step = wasm.emeans_step_f32(bTensor.data, centroids.data, counts, dims, alpha);
      return makeStreamingModel(
        wasm,
        Tensor,
        k,
        (it ?? 0) + 1,
        dims,
        step.centroids,
        step.idxs,
        step.counts,
        metric,
        bTensor,
      );
    },
    map: () => {
      throw new TypeError("Error: map() requires a u8 Tensor.");
    },
  };
}

export function makeTensorFactory(wasm) {
  class Tensor {
    constructor(data, shape) {
      this.dtype = dtypeOf(data);
      this.data = data;
      this.shape = checkShape(shape, data.length);
      this.dims = this.shape[this.shape.length - 1];
      this.rows = this.dims === 0 ? 0 : this.data.length / this.dims;
    }

    reshape(newShape) {
      return new Tensor(this.data, newShape);
    }

    sliceChannels(count) {
      if (!Number.isInteger(count) || count < 1 || count > this.dims) {
        throw new RangeError(`Error: sliceChannels count must be between 1 and ${this.dims}.`);
      }
      if (count === this.dims) {
        return this;
      }
      const Ctor =
        this.dtype === "u8" ? Uint8Array : this.dtype === "f32" ? Float32Array : Float64Array;
      const out = new Ctor(this.rows * count);
      for (let r = 0; r < this.rows; r += 1) {
        const src = r * this.dims;
        const dst = r * count;
        for (let c = 0; c < count; c += 1) {
          out[dst + c] = this.data[src + c];
        }
      }
      return new Tensor(out, [...this.shape.slice(0, -1), count]);
    }

    normalize() {
      if (this.dtype === "u8") {
        throw new TypeError("Error: normalize() requires an f32 or f64 Tensor.");
      }
      const out = new this.data.constructor(this.data);
      for (let r = 0; r < this.rows; r += 1) {
        const o = r * this.dims;
        let normSq = 0;
        for (let d = 0; d < this.dims; d += 1) {
          normSq += out[o + d] * out[o + d];
        }
        if (normSq > 0) {
          const inv = 1 / Math.sqrt(normSq);
          for (let d = 0; d < this.dims; d += 1) {
            out[o + d] *= inv;
          }
        }
      }
      return new Tensor(out, [...this.shape]);
    }

    assign(centroids) {
      const cTensor = centroids instanceof Tensor ? centroids : new Tensor(centroids, [centroids.length / this.dims, this.dims]);
      if (cTensor.dims !== this.dims) {
        throw new RangeError(`Error: centroids dims (${cTensor.dims}) must match tensor dims (${this.dims}).`);
      }
      if (this.dtype === "u8") {
        return wasm.apply_palette_indices(this.data, cTensor.data, this.dims);
      }
      if (this.dtype === "f32") {
        return wasm.assign_f32(this.data, cTensor.data, this.dims);
      }
      return wasm.assign_f64(this.data, cTensor.data, this.dims);
    }

    inertia(centroids, idxs) {
      if (this.dtype === "u8") {
        throw new TypeError("Error: inertia() requires an f32 or f64 Tensor.");
      }
      const cTensor = centroids instanceof Tensor ? centroids : new Tensor(centroids, [centroids.length / this.dims, this.dims]);
      const labels = idxs ?? this.assign(cTensor);
      return this.dtype === "f32"
        ? wasm.inertia_f32(this.data, cTensor.data, labels, this.dims)
        : wasm.inertia_f64(this.data, cTensor.data, labels, this.dims);
    }

    map(palette, options = {}) {
      if (this.dtype !== "u8") {
        throw new TypeError("Error: map() requires a u8 Tensor.");
      }
      const pData = palette instanceof Tensor ? palette.data : palette;
      const { colorSpace, dither } = normalizeOptions(options);
      let mapped;
      if (dither) {
        if (this.shape.length !== 3) {
          throw new RangeError("Error: dithered map() requires a rank-3 [height, width, channels] Tensor.");
        }
        mapped =
          colorSpace === "oklab"
            ? wasm.apply_palette_dithered_oklab(
                this.data,
                this.shape[1],
                this.shape[0],
                pData,
                this.dims,
              )
            : wasm.apply_palette_dithered(
                this.data,
                this.shape[1],
                this.shape[0],
                pData,
                this.dims,
              );
      } else if (colorSpace === "oklab") {
        mapped = wasm.apply_palette_oklab(this.data, pData, this.dims);
      } else {
        mapped = wasm.apply_palette(this.data, pData, this.dims);
      }
      return new Tensor(mapped, [...this.shape.slice(0, -1), 4]);
    }

    toImageData() {
      if (this.dtype !== "u8" || this.shape.length !== 3 || this.dims !== 4) {
        throw new RangeError("Error: toImageData() requires a rank-3 [height, width, 4] u8 Tensor.");
      }
      return makeImageData(this.data, this.shape[1], this.shape[0]);
    }

    initCentroids(k, options = {}) {
      if (this.dtype === "u8") {
        throw new TypeError("Error: initCentroids() requires an f32 or f64 Tensor.");
      }
      const method = options.method ?? "kmeans++";
      if (method !== "kmeans++") {
        throw new RangeError('Error: initCentroids method must be "kmeans++".');
      }
      const seed = options.seed ?? null;
      const flat =
        this.dtype === "f32"
          ? wasm.kmeans_pp_f32(this.data, this.dims, k, seed)
          : wasm.kmeans_pp_f64(this.data, this.dims, k, seed);
      return new Tensor(flat, [flat.length / this.dims, this.dims]);
    }

    silhouette(idxs, options = {}) {
      const maxSamples = options.maxSamples ?? 1024;
      const seed = options.seed ?? null;
      if (this.dtype === "f32") {
        return wasm.silhouette_f32(this.data, idxs, this.dims, maxSamples, seed);
      }
      if (this.dtype === "f64") {
        return wasm.silhouette_f64(this.data, idxs, this.dims, maxSamples, seed);
      }
      return wasm.silhouette_f32(Float32Array.from(this.data), idxs, this.dims, maxSamples, seed);
    }

    autoCluster(options = {}) {
      const kMin = options.kMin ?? 2;
      const kMax = options.kMax ?? Math.min(8, Math.max(kMin, this.rows));
      const criterion = options.criterion ?? "silhouette";
      if (!Number.isInteger(kMin) || !Number.isInteger(kMax) || kMin < 2 || kMax < kMin) {
        throw new RangeError("Error: kMin must be >= 2 and kMax must be >= kMin.");
      }
      if (criterion !== "silhouette" && criterion !== "elbow") {
        throw new RangeError('Error: criterion must be "silhouette" or "elbow".');
      }
      const { maxSamples, ...clusterOpts } = options;
      const scores = [];
      const models = [];
      const refTensor =
        this.dtype === "u8"
          ? new Tensor(Float32Array.from(this.data), [...this.shape])
          : clusterOpts.metric === "cosine"
            ? this.normalize()
            : this;

      for (let k = kMin; k <= kMax; k += 1) {
        const model = this.cluster(k, clusterOpts);
        const idxs = model.idxs ?? model.assign(this);
        const score =
          criterion === "silhouette"
            ? refTensor.silhouette(idxs, { maxSamples, seed: clusterOpts.seed ?? null })
            : refTensor.inertia(
                this.dtype === "u8"
                  ? Float32Array.from(model.centroids.data)
                  : model.centroids,
                idxs,
              );
        scores.push({ k, score });
        models.push(model);
      }

      let bestIdx = 0;
      if (criterion === "silhouette") {
        for (let i = 1; i < scores.length; i += 1) {
          if (scores[i].score > scores[bestIdx].score) {
            bestIdx = i;
          }
        }
      } else if (scores.length > 2) {
        const x0 = scores[0].k;
        const y0 = scores[0].score;
        const x1 = scores[scores.length - 1].k;
        const y1 = scores[scores.length - 1].score;
        const dx = x1 - x0;
        const dy = y1 - y0;
        const norm = Math.hypot(dx, dy) || 1;
        let maxDist = -1;
        for (let i = 0; i < scores.length; i += 1) {
          const dist = Math.abs(dy * scores[i].k - dx * scores[i].score + x1 * y0 - y1 * x0) / norm;
          if (dist > maxDist) {
            maxDist = dist;
            bestIdx = i;
          }
        }
      }

      return { bestK: scores[bestIdx].k, model: models[bestIdx], scores };
    }

    operator(options = {}) {
      if (this.dtype === "u8") {
        throw new TypeError("Error: operator() requires an f32 or f64 Tensor.");
      }
      const data64 = this.dtype === "f64" ? this.data : Float64Array.from(this.data);
      const dims = this.dims;
      const baseTensor = this;
      const inner = new wasm.HamerlyOperator(data64, dims, options.rank ?? null);
      let disposed = false;
      const ensureAlive = () => {
        if (disposed) {
          throw new Error("Error: HamerlyOperator has been disposed.");
        }
      };
      const op = {
        get rows() {
          return inner.rows;
        },
        get dims() {
          return inner.dims;
        },
        get rank() {
          return inner.rank;
        },
        apply(k, applyOpts = {}) {
          ensureAlive();
          const initMode = applyOpts.init ?? "forgy";
          if (initMode !== "forgy" && initMode !== "kmeans++") {
            throw new RangeError('Error: init must be "forgy" or "kmeans++".');
          }
          let init = null;
          if (applyOpts.initialCentroids != null) {
            const rawInit =
              applyOpts.initialCentroids instanceof Tensor
                ? applyOpts.initialCentroids.data
                : applyOpts.initialCentroids;
            init = rawInit instanceof Float64Array ? rawInit : Float64Array.from(rawInit);
          } else if (initMode === "kmeans++") {
            init = wasm.kmeans_pp_f64(data64, dims, k, applyOpts.seed ?? null);
          }
          const raw = inner.apply(
            k,
            applyOpts.maxIter ?? 30,
            applyOpts.convergenceThreshold ?? 0,
            applyOpts.seed ?? null,
            init,
          );
          return makeStreamingModel(
            wasm,
            Tensor,
            raw.k,
            raw.it,
            dims,
            raw.centroids,
            raw.idxs,
            countLabels(raw.idxs, raw.k),
            "euclidean",
            baseTensor.dtype === "f64" ? baseTensor : new Tensor(data64, [...baseTensor.shape]),
          );
        },
        assign(centroids) {
          ensureAlive();
          const cData = centroids instanceof Tensor ? centroids.data : centroids;
          return inner.assign(cData instanceof Float64Array ? cData : Float64Array.from(cData));
        },
        inertia(centroids) {
          ensureAlive();
          const cData = centroids instanceof Tensor ? centroids.data : centroids;
          return inner.inertia(cData instanceof Float64Array ? cData : Float64Array.from(cData));
        },
        autoCluster(autoOpts = {}) {
          ensureAlive();
          const kMin = autoOpts.kMin ?? 2;
          const kMax = autoOpts.kMax ?? Math.min(8, Math.max(kMin, inner.rows));
          const criterion = autoOpts.criterion ?? "silhouette";
          if (!Number.isInteger(kMin) || !Number.isInteger(kMax) || kMin < 2 || kMax < kMin) {
            throw new RangeError("Error: kMin must be >= 2 and kMax must be >= kMin.");
          }
          if (criterion !== "silhouette" && criterion !== "elbow") {
            throw new RangeError('Error: criterion must be "silhouette" or "elbow".');
          }
          const { maxSamples, ...applyOpts } = autoOpts;
          const scores = [];
          const models = [];
          for (let k = kMin; k <= kMax; k += 1) {
            const model = op.apply(k, applyOpts);
            const score =
              criterion === "silhouette"
                ? wasm.silhouette_f64(data64, model.idxs, dims, maxSamples ?? 1024, applyOpts.seed ?? null)
                : inner.inertia(model.centroids.data);
            scores.push({ k, score });
            models.push(model);
          }
          let bestIdx = 0;
          if (criterion === "silhouette") {
            for (let i = 1; i < scores.length; i += 1) {
              if (scores[i].score > scores[bestIdx].score) {
                bestIdx = i;
              }
            }
          } else if (scores.length > 2) {
            const x0 = scores[0].k;
            const y0 = scores[0].score;
            const x1 = scores[scores.length - 1].k;
            const y1 = scores[scores.length - 1].score;
            const dx = x1 - x0;
            const dy = y1 - y0;
            const norm = Math.hypot(dx, dy) || 1;
            let maxDist = -1;
            for (let i = 0; i < scores.length; i += 1) {
              const dist = Math.abs(dy * scores[i].k - dx * scores[i].score + x1 * y0 - y1 * x0) / norm;
              if (dist > maxDist) {
                maxDist = dist;
                bestIdx = i;
              }
            }
          }
          return { bestK: scores[bestIdx].k, model: models[bestIdx], scores };
        },
        dispose() {
          if (!disposed) {
            disposed = true;
            inner.free();
          }
        },
      };
      return op;
    }

    cluster(k, options = {}) {
      const opts = normalizeOptions(options);
      if (this.dtype === "u8") {
        if (opts.colorSpace === "oklab" && this.dims !== 3) {
          throw new RangeError("Error: OKLab quantization currently supports RGB (components = 3).");
        }
        if (this.dims !== 3 && this.dims !== 4) {
          throw new RangeError("Error: u8 Tensor clustering requires 3 (RGB) or 4 (RGBA) channels.");
        }
        let palette;
        if (opts.colorSpace === "oklab") {
          palette =
            opts.solver === "emeans"
              ? wasm.emeans_oklab(this.data, k, opts.epochs, opts.batchSize, opts.seed)
              : wasm.kmeans_oklab(this.data, k, opts.maxIter, opts.convergenceThreshold, opts.seed);
        } else if (this.dims === 3) {
          palette =
            opts.solver === "emeans"
              ? wasm.emeans_rgb(this.data, k, opts.epochs, opts.batchSize, opts.seed)
              : wasm.kmeans_rgb(this.data, k, opts.maxIter, opts.convergenceThreshold, opts.seed);
        } else {
          palette =
            opts.solver === "emeans"
              ? wasm.emeans_rgba(this.data, k, opts.epochs, opts.batchSize, opts.seed)
              : wasm.kmeans_rgba(this.data, k, opts.maxIter, opts.convergenceThreshold, opts.seed);
        }
        const centroids = new Tensor(palette, [palette.length / this.dims, this.dims]);
        return {
          k,
          it: opts.solver === "emeans" ? opts.epochs : null,
          centroids,
          idxs: null,
          assign: (x) => x.assign(centroids),
          inertia: () => {
            throw new TypeError("Error: inertia() requires an f32 or f64 Tensor.");
          },
          map: (x, mapOpts) => x.map(centroids, { colorSpace: opts.colorSpace, ...mapOpts }),
        };
      }

      if (options.optimal) {
        if (this.dtype === "u8") {
          throw new TypeError("Error: optimal 1D clustering requires an f32 or f64 Tensor.");
        }
        if (this.dims !== 1) {
          throw new RangeError("Error: optimal clustering currently supports 1D Tensors (dims = 1).");
        }
        const data64 = this.dtype === "f64" ? this.data : Float64Array.from(this.data);
        const rawOpt = wasm.kmeans_1d_optimal(data64, k);
        const centroidsData =
          this.dtype === "f32" ? Float32Array.from(rawOpt.centroids) : rawOpt.centroids;
        return makeStreamingModel(
          wasm,
          Tensor,
          rawOpt.k,
          rawOpt.it,
          1,
          centroidsData,
          rawOpt.idxs,
          countLabels(rawOpt.idxs, rawOpt.k),
          "euclidean",
          this,
        );
      }

      if (opts.metric === "cosine" && this.dtype !== "f32") {
        throw new TypeError("Error: cosine metric requires an f32 Tensor.");
      }

      const initMode = options.init ?? "forgy";
      if (initMode !== "forgy" && initMode !== "kmeans++") {
        throw new RangeError('Error: init must be "forgy" or "kmeans++".');
      }
      let initialCentroids = null;
      if (options.initialCentroids != null) {
        initialCentroids =
          options.initialCentroids instanceof Tensor
            ? options.initialCentroids.data
            : options.initialCentroids;
      } else if (initMode === "kmeans++" && opts.solver === "kmeans") {
        const source = opts.metric === "cosine" ? this.normalize() : this;
        initialCentroids = source.initCentroids(k, { seed: opts.seed }).data;
      }

      let raw;
      if (opts.metric === "cosine") {
        raw =
          opts.solver === "emeans"
            ? wasm.emeans_cosine_f32(this.data, this.dims, k, opts.epochs, opts.batchSize, opts.seed)
            : wasm.kmeans_cosine_f32(
                this.data,
                this.dims,
                k,
                options.maxIter ?? 30,
                options.convergenceThreshold ?? 0,
                opts.seed,
                initialCentroids,
              );
      } else if (this.dtype === "f32") {
        raw =
          opts.solver === "emeans"
            ? wasm.emeans_f32(this.data, this.dims, k, opts.epochs, opts.batchSize, opts.seed)
            : wasm.kmeans_f32(
                this.data,
                this.dims,
                k,
                options.maxIter ?? 30,
                options.convergenceThreshold ?? 0,
                opts.seed,
                initialCentroids,
              );
      } else {
        raw =
          opts.solver === "emeans"
            ? wasm.emeans_f64(this.data, this.dims, k, opts.epochs, opts.batchSize, opts.seed)
            : wasm.kmeans_f64(
                this.data,
                this.dims,
                k,
                options.maxIter ?? 30,
                options.convergenceThreshold ?? 0,
                opts.seed,
                initialCentroids,
              );
      }

      const counts = countLabels(raw.idxs, raw.k);
      return makeStreamingModel(
        wasm,
        Tensor,
        raw.k,
        raw.it,
        this.dims,
        raw.centroids,
        raw.idxs,
        counts,
        opts.metric,
        this,
      );
    }
  }

  return function tensor(input, shape) {
    if (input instanceof Tensor) {
      return shape ? input.reshape(shape) : input;
    }
    if (isImageDataLike(input)) {
      if (input.data.length !== input.width * input.height * 4) {
        throw new RangeError("Error: ImageData buffer length does not match width * height * 4.");
      }
      return new Tensor(input.data, [input.height, input.width, 4]);
    }
    dtypeOf(input);
    if (shape === undefined) {
      throw new RangeError("Error: shape is required when creating a Tensor from a TypedArray.");
    }
    return new Tensor(input, shape);
  };
}

function toPixelTensor(tensor, input, options) {
  const opts = normalizeOptions(options);
  if (opts.colorSpace === "oklab" && options?.components === 4) {
    throw new RangeError("Error: OKLab quantization currently supports RGB (components = 3).");
  }
  if (isImageDataLike(input)) {
    const t = tensor(input);
    const want = opts.colorSpace === "oklab" ? 3 : (options?.components ?? 4);
    if (want !== 3 && want !== 4) {
      throw new RangeError("Error: components must be 3 for RGB or 4 for RGBA.");
    }
    return { t: t.sliceChannels(want), opts };
  }
  if (input instanceof Uint8Array || input instanceof Uint8ClampedArray) {
    const want = opts.colorSpace === "oklab" ? 3 : (options?.components ?? 4);
    if (want !== 3 && want !== 4) {
      throw new RangeError("Error: components must be 3 for RGB or 4 for RGBA.");
    }
    if (input.length % want !== 0) {
      throw new RangeError(`Error: The length of pixels must be a multiple of ${want}.`);
    }
    return { t: tensor(input, [input.length / want, want]), opts };
  }
  throw new TypeError("Error: input must be an ImageData, Uint8Array, or Uint8ClampedArray.");
}

export function makeExtractPalette(wasm, tensor = makeTensorFactory(wasm)) {
  return function extractPalette(input, k, options = {}) {
    const { t, opts } = toPixelTensor(tensor, input, options);
    const model = t.cluster(k, opts);
    if (t.rows === 0) {
      return [];
    }
    const indices = t.assign(model.centroids);
    const counts = new Uint32Array(k);
    for (let i = 0; i < indices.length; i += 1) {
      counts[indices[i]] += 1;
    }
    const total = indices.length || 1;
    const entries = [];
    const p = model.centroids.data;
    const c = t.dims;
    for (let i = 0; i < k; i += 1) {
      const o = i * c;
      const r = p[o];
      const g = p[o + 1];
      const b = p[o + 2];
      const a = c === 4 ? p[o + 3] : 255;
      entries.push({ r, g, b, a, hex: toHex(r, g, b), count: counts[i], share: counts[i] / total });
    }
    entries.sort((left, right) => right.count - left.count);
    return entries;
  };
}

export function makeQuantizeImageData(wasm, tensor = makeTensorFactory(wasm)) {
  return function quantizeImageData(input, k, options = {}) {
    if (!isImageDataLike(input)) {
      throw new TypeError("Error: quantizeImageData requires an ImageData-like object.");
    }
    const opts = normalizeOptions(options);
    if (opts.colorSpace === "oklab" && options?.components === 4) {
      throw new RangeError("Error: OKLab quantization currently supports RGB (components = 3).");
    }
    const want = opts.colorSpace === "oklab" ? 3 : (options?.components ?? 3);
    if (want !== 3 && want !== 4) {
      throw new RangeError("Error: components must be 3 for RGB or 4 for RGBA.");
    }
    const t = tensor(input).sliceChannels(want);
    const model = t.cluster(k, opts);
    if (t.rows === 0) {
      return makeImageData(new Uint8Array(0), input.width, input.height);
    }
    return model.map(t, { colorSpace: opts.colorSpace, dither: opts.dither }).toImageData();
  };
}
