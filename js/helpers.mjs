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
        mapped = wasm.apply_palette_dithered(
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

      if (opts.metric === "cosine" && this.dtype !== "f32") {
        throw new TypeError("Error: cosine metric requires an f32 Tensor.");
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
              );
      }

      const centroids = new Tensor(raw.centroids, [raw.centroids.length / this.dims, this.dims]);
      const idxs = raw.idxs;
      return {
        k: raw.k,
        it: raw.it,
        centroids,
        idxs,
        assign: (x) => x.assign(centroids),
        inertia: (x = this) =>
          (x === this && opts.metric === "cosine" ? this.normalize() : x).inertia(
            centroids,
            x === this && opts.metric !== "cosine" ? idxs : undefined,
          ),
        map: () => {
          throw new TypeError("Error: map() requires a u8 Tensor.");
        },
      };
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
