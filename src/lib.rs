pub(crate) mod dual_gram;
pub mod emeans;
pub mod hamerly_op;
pub mod kmeans_triangle;
pub mod mono;
pub mod oklab;
pub mod packed_histogram;
pub(crate) mod quant_dot;
pub(crate) mod rgb_grid;
pub mod tensor;
#[cfg(feature = "counters")]
pub mod work;

use js_sys::{
    Array, Float32Array, Float64Array, Function, Object, RangeError, Reflect, TypeError,
    Uint32Array,
};
use tensor::ColorSpace;
use wasm_bindgen::{JsCast, prelude::*};

const RGB_COMPONENTS: usize = 3;
const RGBA_COMPONENTS: usize = 4;
const PACKED_CONVERGENCE_THRESHOLD: f64 = 0.1;
const OKLAB_CONVERGENCE_THRESHOLD: f64 = 1e-5;

fn range_error(message: &str) -> JsValue {
    RangeError::new(message).into()
}

fn type_error(message: &str) -> JsValue {
    TypeError::new(message).into()
}

#[wasm_bindgen(inline_js = r#"
export function make_test_fn() {
    return function test(point, fnDist) {
        const centroids = this.centroids;
        if (!centroids || centroids.length === 0 || !point || point.length !== centroids[0].length) {
            throw new RangeError("Point should have the same length as centroid");
        }
        let minCentroid = 0;
        let minDist = Infinity;
        if (fnDist) {
            for (let i = 0; i < centroids.length; i += 1) {
                const d = fnDist(centroids[i], point);
                if (d < minDist) { minDist = d; minCentroid = i; }
            }
        } else {
            const dims = point.length;
            for (let i = 0; i < centroids.length; i += 1) {
                const centroid = centroids[i];
                let sum = 0;
                for (let d = 0; d < dims; d += 1) {
                    const diff = centroid[d] - point[d];
                    sum += diff * diff;
                }
                if (sum < minDist) { minDist = sum; minCentroid = i; }
            }
        }
        return minCentroid;
    };
}
"#)]
extern "C" {
    fn make_test_fn() -> Function;
}

fn validate_kmeans_common(k: usize, max_iter: usize, threshold: f64) -> Result<(), JsValue> {
    if k < 2 {
        return Err(range_error("Error: k must be greater than or equal to 2."));
    }
    if max_iter < 1 {
        return Err(range_error(
            "Error: max_iter must be greater than or equal to 1.",
        ));
    }
    if !threshold.is_finite() || threshold < 0.0 {
        return Err(range_error("Error: convergence_threshold must be positive"));
    }
    Ok(())
}

fn validate_emeans_common(
    k: usize,
    epochs: usize,
    batch_size: Option<usize>,
) -> Result<(), JsValue> {
    if k < 2 {
        return Err(range_error("Error: k must be greater than or equal to 2."));
    }
    if epochs < 1 {
        return Err(range_error(
            "Error: epochs must be greater than or equal to 1.",
        ));
    }
    if batch_size.is_some_and(|size| size < 1) {
        return Err(range_error(
            "Error: batch_size must be greater than or equal to 1.",
        ));
    }
    Ok(())
}

fn validate_slice_len(slice_name: &str, len: usize, components: usize) -> Result<(), JsValue> {
    if !len.is_multiple_of(components) {
        let msg = match (slice_name, components) {
            ("rgb_slice", 3) => "Error: The length of rgb_slice must be a multiple of 3.",
            ("rgba_slice", 4) => "Error: The length of rgba_slice must be a multiple of 4.",
            _ => "Error: The length of slice must be a multiple of components.",
        };
        return Err(range_error(msg));
    }
    Ok(())
}

fn validate_palette_inputs(
    pixels_len: usize,
    palette_len: usize,
    components: usize,
) -> Result<(), JsValue> {
    if !matches!(components, RGB_COMPONENTS | RGBA_COMPONENTS) {
        return Err(range_error(
            "Error: components must be 3 for RGB or 4 for RGBA.",
        ));
    }
    if !pixels_len.is_multiple_of(components) {
        let msg = match components {
            3 => "Error: The length of pixels must be a multiple of 3.",
            _ => "Error: The length of pixels must be a multiple of 4.",
        };
        return Err(range_error(msg));
    }
    if palette_len == 0 || !palette_len.is_multiple_of(components) {
        return Err(range_error(
            "Error: The length of palette must be a non-zero multiple of components.",
        ));
    }
    Ok(())
}

fn validate_flat_buffer_shape(data_len: usize, dimensions: usize) -> Result<(), JsValue> {
    if dimensions < 1 {
        return Err(range_error(
            "Error: dimensions must be greater than or equal to 1.",
        ));
    }
    if !data_len.is_multiple_of(dimensions) {
        return Err(range_error(
            "Error: The length of data must be a multiple of dimensions.",
        ));
    }
    Ok(())
}

fn validate_finite<T: tensor::Float>(values: &[T]) -> Result<(), JsValue> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(range_error(
            "Error: Data points must contain only finite numbers.",
        ));
    }
    Ok(())
}

fn validate_data_and_centroids<T: tensor::Float>(
    data: &[T],
    centroids: &[T],
    dimensions: usize,
) -> Result<(usize, usize), JsValue> {
    validate_flat_buffer_shape(data.len(), dimensions)?;
    if centroids.is_empty() || !centroids.len().is_multiple_of(dimensions) {
        return Err(range_error(
            "Error: The length of centroids must be a non-zero multiple of dimensions.",
        ));
    }
    Ok((data.len() / dimensions, centroids.len() / dimensions))
}

fn validate_idxs(idxs: &[u32], point_count: usize, k: usize) -> Result<(), JsValue> {
    if idxs.len() != point_count {
        return Err(range_error(
            "Error: idxs length must match the number of data points.",
        ));
    }
    if idxs.iter().any(|&idx| idx as usize >= k) {
        return Err(range_error(
            "Error: idxs contains an out-of-range centroid index.",
        ));
    }
    Ok(())
}

enum PackedSolver {
    Hamerly {
        max_iter: usize,
        threshold: f64,
    },
    Emeans {
        epochs: usize,
        batch_size: Option<usize>,
    },
}

fn run_packed(
    slice: &[u8],
    slice_name: &str,
    components: usize,
    k: usize,
    space: ColorSpace,
    solver: PackedSolver,
    seed: Option<u32>,
) -> Result<Vec<u8>, JsValue> {
    match solver {
        PackedSolver::Hamerly {
            max_iter,
            threshold,
        } => {
            validate_kmeans_common(k, max_iter, threshold)?;
            validate_slice_len(slice_name, slice.len(), components)?;
            if slice.is_empty() {
                return Ok(Vec::new());
            }
            if components == RGB_COMPONENTS && space == ColorSpace::Srgb {
                let cap = if slice.len() / 3 >= 1024 {
                    (slice.len() / 3) * 3 / 4
                } else {
                    usize::MAX
                };
                if let Some(found) = packed_histogram::collapse_with_cap(slice, 3, cap) {
                    if found.distinct > 2048
                        && let Some((centroids, _)) = rgb_grid::kmeans_rgb_collapsed(
                            &found.points,
                            &found.weights,
                            k,
                            max_iter,
                            threshold,
                            seed,
                        )
                    {
                        return Ok(tensor::decode_u8(&centroids, space));
                    }
                    let result = kmeans_triangle::hamerly_kmeans_dispatched_weighted(
                        k,
                        max_iter,
                        threshold,
                        &found.points,
                        3,
                        kmeans_triangle::Optional {
                            weights: Some(&found.weights),
                            seed,
                            ..Default::default()
                        },
                    );
                    return Ok(tensor::decode_u8(&result.centroids, space));
                }
                if let Some((centroids, _)) =
                    rgb_grid::kmeans_rgb_raw(slice, k, max_iter, threshold, seed)
                {
                    return Ok(tensor::decode_u8(&centroids, space));
                }
                let points: Vec<f64> = slice.iter().copied().map(f64::from).collect();
                let result = kmeans_triangle::hamerly_kmeans_dispatched_weighted(
                    k,
                    max_iter,
                    threshold,
                    &points,
                    3,
                    kmeans_triangle::Optional {
                        seed,
                        ..Default::default()
                    },
                );
                return Ok(tensor::decode_u8(&result.centroids, space));
            }
            let (points, weights) = tensor::collapse_u8(slice, components, space);
            let result = kmeans_triangle::hamerly_kmeans_dispatched_weighted(
                k,
                max_iter,
                threshold,
                &points,
                components,
                kmeans_triangle::Optional {
                    weights: weights.as_deref(),
                    seed,
                    ..Default::default()
                },
            );
            Ok(tensor::decode_u8(&result.centroids, space))
        }
        PackedSolver::Emeans { epochs, batch_size } => {
            validate_emeans_common(k, epochs, batch_size)?;
            validate_slice_len(slice_name, slice.len(), components)?;
            if slice.is_empty() {
                return Ok(Vec::new());
            }
            if space == ColorSpace::Srgb {
                let (points_f32, weights) = tensor::collapse_u8_f32(slice, components);
                let result = emeans::emeans_dispatched(
                    k,
                    epochs,
                    &[],
                    components,
                    emeans::EmeansOptions {
                        weights: weights.as_deref(),
                        batch_size,
                        seed,
                        use_f32_assignment: true,
                        use_dot_product: true,
                        points_f32: Some(&points_f32),
                        ..Default::default()
                    },
                );
                Ok(tensor::decode_u8(&result.centroids, space))
            } else {
                let (points, weights) = tensor::collapse_u8(slice, components, space);
                let result = emeans::emeans_dispatched(
                    k,
                    epochs,
                    &points,
                    components,
                    emeans::EmeansOptions {
                        weights: weights.as_deref(),
                        batch_size,
                        seed,
                        use_f32_assignment: true,
                        use_dot_product: false,
                        ..Default::default()
                    },
                );
                Ok(tensor::decode_u8(&result.centroids, space))
            }
        }
    }
}

fn build_result_object(
    k: usize,
    iterations: usize,
    centroids: &[f64],
    dimensions: usize,
    assignments: &[u32],
) -> Result<Object, JsValue> {
    // `Array::new_with_length` would pre-fill with holes before `push`.
    let centroids_array = Array::new();
    if dimensions > 0 {
        for centroid in centroids.chunks_exact(dimensions) {
            let row = Array::new();
            for &value in centroid {
                row.push(&JsValue::from_f64(value));
            }
            centroids_array.push(&row);
        }
    }
    let result_js = Object::new();
    Reflect::set(&result_js, &"k".into(), &JsValue::from_f64(k as f64))?;
    Reflect::set(
        &result_js,
        &"it".into(),
        &JsValue::from_f64(iterations as f64),
    )?;
    Reflect::set(&result_js, &"centroids".into(), &centroids_array)?;
    Reflect::set(&result_js, &"idxs".into(), &Uint32Array::from(assignments))?;
    Reflect::set(&result_js, &"test".into(), &make_test_fn())?;
    Ok(result_js)
}

fn build_flat_result(
    k: usize,
    iterations: usize,
    dimensions: usize,
    centroids: &JsValue,
    assignments: &[u32],
) -> Result<Object, JsValue> {
    let result_js = Object::new();
    Reflect::set(&result_js, &"k".into(), &JsValue::from_f64(k as f64))?;
    Reflect::set(
        &result_js,
        &"it".into(),
        &JsValue::from_f64(iterations as f64),
    )?;
    Reflect::set(
        &result_js,
        &"dimensions".into(),
        &JsValue::from_f64(dimensions as f64),
    )?;
    Reflect::set(&result_js, &"centroids".into(), centroids)?;
    Reflect::set(&result_js, &"idxs".into(), &Uint32Array::from(assignments))?;
    Ok(result_js)
}

fn finalize_cosine_f32(
    norm_data: &[f32],
    centroids_f64: &[f64],
    k: usize,
    iterations: usize,
    dimensions: usize,
) -> Result<Object, JsValue> {
    let mut norm_centroids: Vec<f32> = centroids_f64.iter().map(|&v| v as f32).collect();
    tensor::l2_normalize_rows(&mut norm_centroids, dimensions);
    let idxs = if norm_data.is_empty() {
        Vec::new()
    } else {
        tensor::assign_f32(norm_data, &norm_centroids, dimensions)
    };
    let centroids_js: JsValue = Float32Array::from(norm_centroids.as_slice()).into();
    build_flat_result(k, iterations, dimensions, &centroids_js, &idxs)
}

fn flatten_vector_data(data: &Array) -> Result<(Vec<f64>, usize, usize), JsValue> {
    let point_count = data.length() as usize;
    if point_count == 0 {
        return Ok((Vec::new(), 0, 0));
    }
    let first_point: Array = data
        .get(0)
        .dyn_into()
        .map_err(|_| type_error("Error: Each data point must be an array of finite numbers."))?;
    let dimension = first_point.length() as usize;
    let mut points = Vec::with_capacity(point_count * dimension);
    for row_index in 0..point_count {
        let point_array: Array = data.get(row_index as u32).dyn_into().map_err(|_| {
            type_error("Error: Each data point must be an array of finite numbers.")
        })?;
        if point_array.length() as usize != dimension {
            return Err(range_error(
                "Error: All data points must have the same dimension.",
            ));
        }
        for col_index in 0..dimension {
            let value = point_array.get(col_index as u32).as_f64().ok_or_else(|| {
                type_error("Error: Each data point must be an array of finite numbers.")
            })?;
            if !value.is_finite() {
                return Err(range_error(
                    "Error: Data points must contain only finite numbers.",
                ));
            }
            points.push(value);
        }
    }
    Ok((points, dimension, point_count))
}

// Re-exported native helpers kept for backwards compatibility.
pub fn assign_f32_native(data: &[f32], centroids: &[f32], dimensions: usize) -> Vec<u32> {
    tensor::assign_f32(data, centroids, dimensions)
}
pub fn assign_f64_native(data: &[f64], centroids: &[f64], dimensions: usize) -> Vec<u32> {
    tensor::assign_f64(data, centroids, dimensions)
}
pub fn inertia_f32_native(data: &[f32], centroids: &[f32], idxs: &[u32], dimensions: usize) -> f64 {
    tensor::inertia(data, centroids, idxs, dimensions)
}
pub fn inertia_f64_native(data: &[f64], centroids: &[f64], idxs: &[u32], dimensions: usize) -> f64 {
    tensor::inertia(data, centroids, idxs, dimensions)
}
pub fn l2_normalize_rows_f32(data: &mut [f32], dimensions: usize) {
    tensor::l2_normalize_rows(data, dimensions);
}
pub fn l2_normalize_rows_f64(data: &mut [f64], dimensions: usize) {
    tensor::l2_normalize_rows(data, dimensions);
}

#[wasm_bindgen(skip_typescript)]
pub fn kmeans_rgb(
    rgb_slice: &[u8],
    k: usize,
    max_iter: usize,
    convergence_threshold: Option<f64>,
    seed: Option<u32>,
) -> Result<Vec<u8>, JsValue> {
    let threshold = convergence_threshold.unwrap_or(PACKED_CONVERGENCE_THRESHOLD);
    run_packed(
        rgb_slice,
        "rgb_slice",
        RGB_COMPONENTS,
        k,
        ColorSpace::Srgb,
        PackedSolver::Hamerly {
            max_iter,
            threshold,
        },
        seed,
    )
}

#[wasm_bindgen(skip_typescript)]
pub fn kmeans_rgba(
    rgba_slice: &[u8],
    k: usize,
    max_iter: usize,
    convergence_threshold: Option<f64>,
    seed: Option<u32>,
) -> Result<Vec<u8>, JsValue> {
    let threshold = convergence_threshold.unwrap_or(PACKED_CONVERGENCE_THRESHOLD);
    run_packed(
        rgba_slice,
        "rgba_slice",
        RGBA_COMPONENTS,
        k,
        ColorSpace::Srgb,
        PackedSolver::Hamerly {
            max_iter,
            threshold,
        },
        seed,
    )
}

#[wasm_bindgen(skip_typescript)]
pub fn kmeans_oklab(
    rgb_slice: &[u8],
    k: usize,
    max_iter: usize,
    convergence_threshold: Option<f64>,
    seed: Option<u32>,
) -> Result<Vec<u8>, JsValue> {
    let threshold = convergence_threshold.unwrap_or(OKLAB_CONVERGENCE_THRESHOLD);
    run_packed(
        rgb_slice,
        "rgb_slice",
        RGB_COMPONENTS,
        k,
        ColorSpace::Oklab,
        PackedSolver::Hamerly {
            max_iter,
            threshold,
        },
        seed,
    )
}

#[wasm_bindgen(skip_typescript)]
pub fn emeans_rgb(
    rgb_slice: &[u8],
    k: usize,
    epochs: Option<u32>,
    batch_size: Option<u32>,
    seed: Option<u32>,
) -> Result<Vec<u8>, JsValue> {
    run_packed(
        rgb_slice,
        "rgb_slice",
        RGB_COMPONENTS,
        k,
        ColorSpace::Srgb,
        PackedSolver::Emeans {
            epochs: epochs.map_or(emeans::DEFAULT_EPOCHS, |v| v as usize),
            batch_size: batch_size.map(|v| v as usize),
        },
        seed,
    )
}

#[wasm_bindgen(skip_typescript)]
pub fn emeans_rgba(
    rgba_slice: &[u8],
    k: usize,
    epochs: Option<u32>,
    batch_size: Option<u32>,
    seed: Option<u32>,
) -> Result<Vec<u8>, JsValue> {
    run_packed(
        rgba_slice,
        "rgba_slice",
        RGBA_COMPONENTS,
        k,
        ColorSpace::Srgb,
        PackedSolver::Emeans {
            epochs: epochs.map_or(emeans::DEFAULT_EPOCHS, |v| v as usize),
            batch_size: batch_size.map(|v| v as usize),
        },
        seed,
    )
}

#[wasm_bindgen(skip_typescript)]
pub fn emeans_oklab(
    rgb_slice: &[u8],
    k: usize,
    epochs: Option<u32>,
    batch_size: Option<u32>,
    seed: Option<u32>,
) -> Result<Vec<u8>, JsValue> {
    run_packed(
        rgb_slice,
        "rgb_slice",
        RGB_COMPONENTS,
        k,
        ColorSpace::Oklab,
        PackedSolver::Emeans {
            epochs: epochs.map_or(emeans::DEFAULT_EPOCHS, |v| v as usize),
            batch_size: batch_size.map(|v| v as usize),
        },
        seed,
    )
}

#[wasm_bindgen(skip_typescript)]
pub fn apply_palette(pixels: &[u8], palette: &[u8], components: usize) -> Result<Vec<u8>, JsValue> {
    validate_palette_inputs(pixels.len(), palette.len(), components)?;
    Ok(packed_histogram::map_to_rgba(pixels, palette, components))
}

#[wasm_bindgen(skip_typescript)]
pub fn apply_palette_oklab(
    pixels: &[u8],
    palette: &[u8],
    components: usize,
) -> Result<Vec<u8>, JsValue> {
    validate_palette_inputs(pixels.len(), palette.len(), components)?;
    Ok(packed_histogram::map_to_rgba_oklab(
        pixels, palette, components,
    ))
}

#[wasm_bindgen(skip_typescript)]
pub fn apply_palette_indices(
    pixels: &[u8],
    palette: &[u8],
    components: usize,
) -> Result<Vec<u32>, JsValue> {
    validate_palette_inputs(pixels.len(), palette.len(), components)?;
    Ok(packed_histogram::map_to_indices(
        pixels, palette, components,
    ))
}

#[wasm_bindgen(skip_typescript)]
pub fn apply_palette_dithered(
    pixels: &[u8],
    width: usize,
    height: usize,
    palette: &[u8],
    components: usize,
) -> Result<Vec<u8>, JsValue> {
    validate_palette_inputs(pixels.len(), palette.len(), components)?;
    let expected = width
        .checked_mul(height)
        .and_then(|c| c.checked_mul(components));
    if expected != Some(pixels.len()) {
        return Err(range_error(
            "Error: pixels length must equal width * height * components.",
        ));
    }
    Ok(packed_histogram::map_to_rgba_dithered(
        pixels, width, height, palette, components,
    ))
}

#[wasm_bindgen(skip_typescript)]
pub fn kmeans(
    data: Array,
    k: usize,
    max_iter: usize,
    convergence_threshold: Option<f64>,
    seed: Option<u32>,
) -> Result<Object, JsValue> {
    let threshold = convergence_threshold.unwrap_or(0.0);
    validate_kmeans_common(k, max_iter, threshold)?;
    let (points, dimension, _) = flatten_vector_data(&data)?;
    let result = kmeans_triangle::hamerly_kmeans_dispatched_weighted(
        k,
        max_iter,
        threshold,
        &points,
        dimension,
        kmeans_triangle::Optional {
            seed,
            ..Default::default()
        },
    );
    build_result_object(
        k,
        result.iterations,
        &result.centroids,
        result.dimensions,
        &result.assignments(),
    )
}

#[wasm_bindgen(skip_typescript)]
pub struct HamerlyOperator {
    inner: hamerly_op::HamerlyOperator,
}

#[wasm_bindgen]
impl HamerlyOperator {
    #[wasm_bindgen(constructor)]
    pub fn new(
        data: &[f64],
        dimensions: usize,
        subspace_rank: Option<usize>,
    ) -> Result<HamerlyOperator, JsValue> {
        validate_flat_buffer_shape(data.len(), dimensions)?;
        validate_finite(data)?;
        if subspace_rank == Some(0) {
            return Err(range_error(
                "Error: subspace_rank must be greater than or equal to 1.",
            ));
        }
        Ok(Self {
            inner: hamerly_op::HamerlyOperator::build(data, dimensions, subspace_rank),
        })
    }

    pub fn apply(
        &self,
        k: usize,
        max_iter: usize,
        convergence_threshold: Option<f64>,
        seed: Option<u32>,
        initial_centroids: Option<Vec<f64>>,
    ) -> Result<Object, JsValue> {
        let threshold = convergence_threshold.unwrap_or(0.0);
        validate_kmeans_common(k, max_iter, threshold)?;
        if let Some(ref init) = initial_centroids {
            if init.len() != k * self.inner.dimensions() {
                return Err(range_error(
                    "Error: initial_centroids length must equal k * dimensions.",
                ));
            }
            validate_finite(init)?;
        }
        let res = self
            .inner
            .apply(k, max_iter, threshold, seed, initial_centroids.as_deref());
        let centroids_js: JsValue = Float64Array::from(res.centroids.as_slice()).into();
        build_flat_result(
            k,
            res.iterations,
            res.dimensions,
            &centroids_js,
            &res.assignments,
        )
    }

    pub fn assign(&self, centroids: &[f64]) -> Result<Vec<u32>, JsValue> {
        let dims = self.inner.dimensions();
        if dims == 0 || centroids.is_empty() || !centroids.len().is_multiple_of(dims) {
            return Err(range_error(
                "Error: centroids length must be a non-zero multiple of dimensions.",
            ));
        }
        validate_finite(centroids)?;
        Ok(self.inner.assign(centroids))
    }

    pub fn inertia(&self, centroids: &[f64]) -> Result<f64, JsValue> {
        let dims = self.inner.dimensions();
        if dims == 0 || centroids.is_empty() || !centroids.len().is_multiple_of(dims) {
            return Err(range_error(
                "Error: centroids length must be a non-zero multiple of dimensions.",
            ));
        }
        validate_finite(centroids)?;
        Ok(self.inner.inertia(centroids))
    }

    #[wasm_bindgen(getter)]
    pub fn rows(&self) -> usize {
        self.inner.point_count()
    }

    #[wasm_bindgen(getter)]
    pub fn dims(&self) -> usize {
        self.inner.dimensions()
    }

    #[wasm_bindgen(getter)]
    pub fn rank(&self) -> usize {
        self.inner.subspace_rank()
    }
}

#[wasm_bindgen(skip_typescript)]
pub fn kmeans_1d_optimal(data: &[f64], k: usize) -> Result<Object, JsValue> {
    if k < 1 {
        return Err(range_error("Error: k must be greater than or equal to 1."));
    }
    validate_finite(data)?;
    let (centroids, idxs) = mono::kmeans_1d_optimal(data, k);
    let centroids_js: JsValue = Float64Array::from(centroids.as_slice()).into();
    build_flat_result(k, usize::from(!data.is_empty()), 1, &centroids_js, &idxs)
}

#[wasm_bindgen(skip_typescript)]
pub fn kmeans_f64(
    data: &[f64],
    dimensions: usize,
    k: usize,
    max_iter: usize,
    convergence_threshold: Option<f64>,
    seed: Option<u32>,
    initial_centroids: Option<Vec<f64>>,
) -> Result<Object, JsValue> {
    let threshold = convergence_threshold.unwrap_or(0.0);
    validate_kmeans_common(k, max_iter, threshold)?;
    validate_flat_buffer_shape(data.len(), dimensions)?;
    validate_finite(data)?;
    if let Some(ref init) = initial_centroids {
        if init.len() != k * dimensions {
            return Err(range_error(
                "Error: initial_centroids length must equal k * dimensions.",
            ));
        }
        validate_finite(init)?;
    }
    let result = kmeans_triangle::hamerly_kmeans_dispatched_weighted(
        k,
        max_iter,
        threshold,
        data,
        dimensions,
        kmeans_triangle::Optional {
            initial_centroids: initial_centroids.as_deref(),
            seed,
            ..Default::default()
        },
    );
    let centroids_js: JsValue = Float64Array::from(result.centroids.as_slice()).into();
    build_flat_result(
        k,
        result.iterations,
        result.dimensions,
        &centroids_js,
        &result.assignments(),
    )
}

#[wasm_bindgen(skip_typescript)]
pub fn kmeans_f32(
    data: &[f32],
    dimensions: usize,
    k: usize,
    max_iter: usize,
    convergence_threshold: Option<f64>,
    seed: Option<u32>,
    initial_centroids: Option<Vec<f32>>,
) -> Result<Object, JsValue> {
    let threshold = convergence_threshold.unwrap_or(0.0);
    validate_kmeans_common(k, max_iter, threshold)?;
    validate_flat_buffer_shape(data.len(), dimensions)?;
    let use_f32 = tensor::validate_and_classify_f32(data)
        .ok_or_else(|| range_error("Error: Data points must contain only finite numbers."))?;
    let init_f32_safe = match initial_centroids {
        Some(ref init) => {
            if init.len() != k * dimensions {
                return Err(range_error(
                    "Error: initial_centroids length must equal k * dimensions.",
                ));
            }
            tensor::validate_and_classify_f32(init).ok_or_else(|| {
                range_error("Error: Data points must contain only finite numbers.")
            })?
        }
        None => true,
    };
    if use_f32 && init_f32_safe {
        let result = kmeans_triangle::kmeans_f32_dispatched_with_init(
            data,
            dimensions,
            k,
            max_iter,
            threshold,
            seed,
            initial_centroids.as_deref(),
        );
        let centroids_js: JsValue = Float32Array::from(result.centroids.as_slice()).into();
        build_flat_result(
            k,
            result.iterations,
            dimensions,
            &centroids_js,
            &result.assignments,
        )
    } else {
        let points: Vec<f64> = data.iter().map(|&v| f64::from(v)).collect();
        let init_f64: Option<Vec<f64>> = initial_centroids
            .as_deref()
            .map(|init| init.iter().map(|&v| f64::from(v)).collect());
        let result = kmeans_triangle::hamerly_kmeans_dispatched_weighted(
            k,
            max_iter,
            threshold,
            &points,
            dimensions,
            kmeans_triangle::Optional {
                initial_centroids: init_f64.as_deref(),
                seed,
                ..Default::default()
            },
        );
        let c32: Vec<f32> = result.centroids.iter().map(|&v| v as f32).collect();
        let centroids_js: JsValue = Float32Array::from(c32.as_slice()).into();
        build_flat_result(
            k,
            result.iterations,
            result.dimensions,
            &centroids_js,
            &result.assignments(),
        )
    }
}

#[wasm_bindgen(skip_typescript)]
pub fn emeans(
    data: Array,
    k: usize,
    epochs: Option<u32>,
    batch_size: Option<u32>,
    seed: Option<u32>,
) -> Result<Object, JsValue> {
    let epochs = epochs.map_or(emeans::DEFAULT_EPOCHS, |v| v as usize);
    let batch_size = batch_size.map(|v| v as usize);
    validate_emeans_common(k, epochs, batch_size)?;
    let (points, dimension, _) = flatten_vector_data(&data)?;
    let result = emeans::emeans_dispatched(
        k,
        epochs,
        &points,
        dimension,
        emeans::EmeansOptions {
            batch_size,
            capture_assignments: true,
            seed,
            ..Default::default()
        },
    );
    build_result_object(
        k,
        result.epochs,
        &result.centroids,
        result.dimensions,
        result.assignments(),
    )
}

#[wasm_bindgen(skip_typescript)]
pub fn emeans_f64(
    data: &[f64],
    dimensions: usize,
    k: usize,
    epochs: Option<u32>,
    batch_size: Option<u32>,
    seed: Option<u32>,
) -> Result<Object, JsValue> {
    let epochs = epochs.map_or(emeans::DEFAULT_EPOCHS, |v| v as usize);
    let batch_size = batch_size.map(|v| v as usize);
    validate_emeans_common(k, epochs, batch_size)?;
    validate_flat_buffer_shape(data.len(), dimensions)?;
    validate_finite(data)?;
    let result = emeans::emeans_dispatched(
        k,
        epochs,
        data,
        dimensions,
        emeans::EmeansOptions {
            batch_size,
            capture_assignments: true,
            seed,
            ..Default::default()
        },
    );
    let centroids_js: JsValue = Float64Array::from(result.centroids.as_slice()).into();
    build_flat_result(
        k,
        result.epochs,
        result.dimensions,
        &centroids_js,
        result.assignments(),
    )
}

#[wasm_bindgen(skip_typescript)]
pub fn emeans_f32(
    data: &[f32],
    dimensions: usize,
    k: usize,
    epochs: Option<u32>,
    batch_size: Option<u32>,
    seed: Option<u32>,
) -> Result<Object, JsValue> {
    let epochs = epochs.map_or(emeans::DEFAULT_EPOCHS, |v| v as usize);
    let batch_size = batch_size.map(|v| v as usize);
    validate_emeans_common(k, epochs, batch_size)?;
    validate_flat_buffer_shape(data.len(), dimensions)?;
    let use_f32 = tensor::validate_and_classify_f32(data)
        .ok_or_else(|| range_error("Error: Data points must contain only finite numbers."))?;
    let result = if use_f32 {
        emeans::emeans_dispatched(
            k,
            epochs,
            &[],
            dimensions,
            emeans::EmeansOptions {
                batch_size,
                capture_assignments: true,
                seed,
                use_f32_assignment: true,
                use_dot_product: true,
                points_f32: Some(data),
                ..Default::default()
            },
        )
    } else {
        let points: Vec<f64> = data.iter().map(|&v| f64::from(v)).collect();
        emeans::emeans_dispatched(
            k,
            epochs,
            &points,
            dimensions,
            emeans::EmeansOptions {
                batch_size,
                capture_assignments: true,
                seed,
                ..Default::default()
            },
        )
    };
    let c32: Vec<f32> = result.centroids.iter().map(|&v| v as f32).collect();
    let centroids_js: JsValue = Float32Array::from(c32.as_slice()).into();
    build_flat_result(
        k,
        result.epochs,
        result.dimensions,
        &centroids_js,
        result.assignments(),
    )
}

#[wasm_bindgen(skip_typescript)]
pub fn assign_f32(data: &[f32], centroids: &[f32], dimensions: usize) -> Result<Vec<u32>, JsValue> {
    validate_data_and_centroids(data, centroids, dimensions)?;
    validate_finite(data)?;
    validate_finite(centroids)?;
    Ok(tensor::assign_f32(data, centroids, dimensions))
}

#[wasm_bindgen(skip_typescript)]
pub fn assign_f64(data: &[f64], centroids: &[f64], dimensions: usize) -> Result<Vec<u32>, JsValue> {
    validate_data_and_centroids(data, centroids, dimensions)?;
    validate_finite(data)?;
    validate_finite(centroids)?;
    Ok(tensor::assign_f64(data, centroids, dimensions))
}

#[wasm_bindgen(skip_typescript)]
pub fn inertia_f32(
    data: &[f32],
    centroids: &[f32],
    idxs: &[u32],
    dimensions: usize,
) -> Result<f64, JsValue> {
    let (point_count, k) = validate_data_and_centroids(data, centroids, dimensions)?;
    validate_finite(data)?;
    validate_finite(centroids)?;
    validate_idxs(idxs, point_count, k)?;
    Ok(tensor::inertia(data, centroids, idxs, dimensions))
}

#[wasm_bindgen(skip_typescript)]
pub fn inertia_f64(
    data: &[f64],
    centroids: &[f64],
    idxs: &[u32],
    dimensions: usize,
) -> Result<f64, JsValue> {
    let (point_count, k) = validate_data_and_centroids(data, centroids, dimensions)?;
    validate_finite(data)?;
    validate_finite(centroids)?;
    validate_idxs(idxs, point_count, k)?;
    Ok(tensor::inertia(data, centroids, idxs, dimensions))
}

#[wasm_bindgen(skip_typescript)]
pub fn kmeans_cosine_f32(
    data: &[f32],
    dimensions: usize,
    k: usize,
    max_iter: usize,
    convergence_threshold: Option<f64>,
    seed: Option<u32>,
    initial_centroids: Option<Vec<f32>>,
) -> Result<Object, JsValue> {
    let threshold = convergence_threshold.unwrap_or(0.0);
    validate_kmeans_common(k, max_iter, threshold)?;
    validate_flat_buffer_shape(data.len(), dimensions)?;
    validate_finite(data)?;
    let mut norm_data = data.to_vec();
    tensor::l2_normalize_rows(&mut norm_data, dimensions);
    let norm_init = match initial_centroids {
        Some(mut init) => {
            if init.len() != k * dimensions {
                return Err(range_error(
                    "Error: initial_centroids length must equal k * dimensions.",
                ));
            }
            validate_finite(&init)?;
            tensor::l2_normalize_rows(&mut init, dimensions);
            Some(init)
        }
        None => None,
    };
    let result = kmeans_triangle::kmeans_f32_dispatched_with_init(
        &norm_data,
        dimensions,
        k,
        max_iter,
        threshold,
        seed,
        norm_init.as_deref(),
    );
    let mut norm_centroids = result.centroids;
    tensor::l2_normalize_rows(&mut norm_centroids, dimensions);
    let idxs = if norm_data.is_empty() {
        Vec::new()
    } else {
        tensor::assign_f32(&norm_data, &norm_centroids, dimensions)
    };
    let centroids_js: JsValue = Float32Array::from(norm_centroids.as_slice()).into();
    build_flat_result(k, result.iterations, dimensions, &centroids_js, &idxs)
}

#[wasm_bindgen(skip_typescript)]
pub fn apply_palette_dithered_oklab(
    pixels: &[u8],
    width: usize,
    height: usize,
    palette: &[u8],
    components: usize,
) -> Result<Vec<u8>, JsValue> {
    validate_palette_inputs(pixels.len(), palette.len(), components)?;
    let expected = width
        .checked_mul(height)
        .and_then(|c| c.checked_mul(components));
    if expected != Some(pixels.len()) {
        return Err(range_error(
            "Error: pixels length must equal width * height * components.",
        ));
    }
    Ok(packed_histogram::map_to_rgba_dithered_oklab(
        pixels, width, height, palette, components,
    ))
}

#[wasm_bindgen(skip_typescript)]
pub fn kmeans_pp_f32(
    data: &[f32],
    dimensions: usize,
    k: usize,
    seed: Option<u32>,
) -> Result<Vec<f32>, JsValue> {
    if k < 1 {
        return Err(range_error("Error: k must be greater than or equal to 1."));
    }
    validate_flat_buffer_shape(data.len(), dimensions)?;
    validate_finite(data)?;
    Ok(tensor::kmeans_pp_f32(data, dimensions, k, seed))
}

#[wasm_bindgen(skip_typescript)]
pub fn kmeans_pp_f64(
    data: &[f64],
    dimensions: usize,
    k: usize,
    seed: Option<u32>,
) -> Result<Vec<f64>, JsValue> {
    if k < 1 {
        return Err(range_error("Error: k must be greater than or equal to 1."));
    }
    validate_flat_buffer_shape(data.len(), dimensions)?;
    validate_finite(data)?;
    Ok(tensor::kmeans_pp_f64(data, dimensions, k, seed))
}

#[wasm_bindgen(skip_typescript)]
pub fn silhouette_f32(
    data: &[f32],
    idxs: &[u32],
    dimensions: usize,
    max_samples: Option<usize>,
    seed: Option<u32>,
) -> Result<f64, JsValue> {
    validate_flat_buffer_shape(data.len(), dimensions)?;
    validate_finite(data)?;
    if idxs.len() != data.len() / dimensions {
        return Err(range_error(
            "Error: idxs length must match the number of data points.",
        ));
    }
    Ok(tensor::silhouette(
        data,
        idxs,
        dimensions,
        max_samples.unwrap_or(1024),
        seed,
    ))
}

#[wasm_bindgen(skip_typescript)]
pub fn silhouette_f64(
    data: &[f64],
    idxs: &[u32],
    dimensions: usize,
    max_samples: Option<usize>,
    seed: Option<u32>,
) -> Result<f64, JsValue> {
    validate_flat_buffer_shape(data.len(), dimensions)?;
    validate_finite(data)?;
    if idxs.len() != data.len() / dimensions {
        return Err(range_error(
            "Error: idxs length must match the number of data points.",
        ));
    }
    Ok(tensor::silhouette(
        data,
        idxs,
        dimensions,
        max_samples.unwrap_or(1024),
        seed,
    ))
}

#[wasm_bindgen(skip_typescript)]
pub fn emeans_step_f32(
    data: &[f32],
    centroids: &[f32],
    counts: &[f64],
    dimensions: usize,
    alpha: f64,
) -> Result<Object, JsValue> {
    let (_n, k) = validate_data_and_centroids(data, centroids, dimensions)?;
    validate_finite(data)?;
    validate_finite(centroids)?;
    if counts.len() != k {
        return Err(range_error(
            "Error: counts length must match the number of centroids.",
        ));
    }
    if counts.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(range_error(
            "Error: counts must contain only non-negative finite numbers.",
        ));
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha > 1.0 {
        return Err(range_error("Error: alpha must be in (0, 1]."));
    }
    let (next_c, next_counts, idxs) =
        emeans::emeans_step_f32(data, centroids, counts, dimensions, alpha);
    let out = Object::new();
    Reflect::set(
        &out,
        &"centroids".into(),
        &Float32Array::from(next_c.as_slice()),
    )?;
    Reflect::set(
        &out,
        &"counts".into(),
        &Float64Array::from(next_counts.as_slice()),
    )?;
    Reflect::set(&out, &"idxs".into(), &Uint32Array::from(idxs.as_slice()))?;
    Ok(out)
}

#[wasm_bindgen(skip_typescript)]
pub fn emeans_cosine_f32(
    data: &[f32],
    dimensions: usize,
    k: usize,
    epochs: Option<u32>,
    batch_size: Option<u32>,
    seed: Option<u32>,
) -> Result<Object, JsValue> {
    let epochs = epochs.map_or(emeans::DEFAULT_EPOCHS, |v| v as usize);
    let batch_size = batch_size.map(|v| v as usize);
    validate_emeans_common(k, epochs, batch_size)?;
    validate_flat_buffer_shape(data.len(), dimensions)?;
    validate_finite(data)?;
    let mut norm_data = data.to_vec();
    tensor::l2_normalize_rows(&mut norm_data, dimensions);
    let result = emeans::emeans_dispatched(
        k,
        epochs,
        &[],
        dimensions,
        emeans::EmeansOptions {
            batch_size,
            capture_assignments: false,
            seed,
            use_f32_assignment: true,
            use_dot_product: true,
            points_f32: Some(&norm_data),
            ..Default::default()
        },
    );
    finalize_cosine_f32(
        &norm_data,
        &result.centroids,
        k,
        result.epochs,
        result.dimensions,
    )
}

#[wasm_bindgen(typescript_custom_section)]
const KMEANS_TYPE: &'static str = r#"
export type ByteBuffer = Uint8Array | Uint8ClampedArray;

export interface IKmeansResult {
    /** The number of iterations performed until convergence, or completed passes for `emeans` */
    it: number;
    /** The cluster size */
    k: number;
    /** The value for each centroid of the cluster */
    centroids: number[][];
    /** The index to the centroid corresponding to each value of the data array */
    idxs: Uint32Array;
    /** Function to test new point membership */
    test: (point: number[], fnDist?: (a: number[], b: number[]) => number) => number;
}

export interface IFlatKmeansResultF64 {
    /** The number of iterations performed until convergence, or completed passes for `emeans_f64` */
    it: number;
    /** The cluster size */
    k: number;
    /** Number of components per vector */
    dimensions: number;
    /** Flat row-major centroids (`k * dimensions` values) */
    centroids: Float64Array;
    /** The index of the centroid corresponding to each input point */
    idxs: Uint32Array;
}

export interface IFlatKmeansResultF32 {
    /** The number of iterations performed until convergence, or completed passes for `emeans_f32` */
    it: number;
    /** The cluster size */
    k: number;
    /** Number of components per vector */
    dimensions: number;
    /** Flat row-major centroids (`k * dimensions` values) */
    centroids: Float32Array;
    /** The index of the centroid corresponding to each input point */
    idxs: Uint32Array;
}

export interface IEmeansStepResultF32 {
    /** Updated flat row-major centroids (`k * dimensions` values) */
    centroids: Float32Array;
    /** Updated decayed cluster counts (`k` values) */
    counts: Float64Array;
    /** Assignment index for each point in the incoming batch */
    idxs: Uint32Array;
}

export function kmeans(data: Array<Array<number>>, k: number, max_iter: number, convergence_threshold?: number | null, seed?: number | null): IKmeansResult;
export function kmeans_f64(data: Float64Array, dimensions: number, k: number, max_iter: number, convergence_threshold?: number | null, seed?: number | null, initial_centroids?: Float64Array | null): IFlatKmeansResultF64;
export function kmeans_1d_optimal(data: Float64Array, k: number): IFlatKmeansResultF64;
export function kmeans_f32(data: Float32Array, dimensions: number, k: number, max_iter: number, convergence_threshold?: number | null, seed?: number | null, initial_centroids?: Float32Array | null): IFlatKmeansResultF32;
export function emeans(data: Array<Array<number>>, k: number, epochs?: number | null, batch_size?: number | null, seed?: number | null): IKmeansResult;
export function emeans_f64(data: Float64Array, dimensions: number, k: number, epochs?: number | null, batch_size?: number | null, seed?: number | null): IFlatKmeansResultF64;
export function emeans_f32(data: Float32Array, dimensions: number, k: number, epochs?: number | null, batch_size?: number | null, seed?: number | null): IFlatKmeansResultF32;
export function emeans_step_f32(data: Float32Array, centroids: Float32Array, counts: Float64Array, dimensions: number, alpha: number): IEmeansStepResultF32;
export function kmeans_rgb(rgb_slice: ByteBuffer, k: number, max_iter: number, convergence_threshold?: number | null, seed?: number | null): Uint8Array;
export function kmeans_rgba(rgba_slice: ByteBuffer, k: number, max_iter: number, convergence_threshold?: number | null, seed?: number | null): Uint8Array;
export function emeans_rgb(rgb_slice: ByteBuffer, k: number, epochs?: number | null, batch_size?: number | null, seed?: number | null): Uint8Array;
export function emeans_rgba(rgba_slice: ByteBuffer, k: number, epochs?: number | null, batch_size?: number | null, seed?: number | null): Uint8Array;
export function kmeans_oklab(rgb_slice: ByteBuffer, k: number, max_iter: number, convergence_threshold?: number | null, seed?: number | null): Uint8Array;
export function emeans_oklab(rgb_slice: ByteBuffer, k: number, epochs?: number | null, batch_size?: number | null, seed?: number | null): Uint8Array;
export function apply_palette(pixels: ByteBuffer, palette: ByteBuffer, components: number): Uint8Array;
export function apply_palette_oklab(pixels: ByteBuffer, palette: ByteBuffer, components: number): Uint8Array;
export function apply_palette_indices(pixels: ByteBuffer, palette: ByteBuffer, components: number): Uint32Array;
export function apply_palette_dithered(pixels: ByteBuffer, width: number, height: number, palette: ByteBuffer, components: number): Uint8Array;
export function apply_palette_dithered_oklab(pixels: ByteBuffer, width: number, height: number, palette: ByteBuffer, components: number): Uint8Array;
export function assign_f32(data: Float32Array, centroids: Float32Array, dimensions: number): Uint32Array;
export function assign_f64(data: Float64Array, centroids: Float64Array, dimensions: number): Uint32Array;
export function inertia_f32(data: Float32Array, centroids: Float32Array, idxs: Uint32Array, dimensions: number): number;
export function inertia_f64(data: Float64Array, centroids: Float64Array, idxs: Uint32Array, dimensions: number): number;
export function kmeans_pp_f32(data: Float32Array, dimensions: number, k: number, seed?: number | null): Float32Array;
export function kmeans_pp_f64(data: Float64Array, dimensions: number, k: number, seed?: number | null): Float64Array;
export function silhouette_f32(data: Float32Array, idxs: Uint32Array, dimensions: number, max_samples?: number | null, seed?: number | null): number;
export function silhouette_f64(data: Float64Array, idxs: Uint32Array, dimensions: number, max_samples?: number | null, seed?: number | null): number;
export function kmeans_cosine_f32(data: Float32Array, dimensions: number, k: number, max_iter: number, convergence_threshold?: number | null, seed?: number | null, initial_centroids?: Float32Array | null): IFlatKmeansResultF32;
export function emeans_cosine_f32(data: Float32Array, dimensions: number, k: number, epochs?: number | null, batch_size?: number | null, seed?: number | null): IFlatKmeansResultF32;

export class HamerlyOperator {
    constructor(data: Float64Array, dimensions: number, subspace_rank?: number | null);
    apply(k: number, max_iter: number, convergence_threshold?: number | null, seed?: number | null, initial_centroids?: Float64Array | null): IFlatKmeansResultF64;
    assign(centroids: Float64Array): Uint32Array;
    inertia(centroids: Float64Array): number;
    free(): void;
    readonly rows: number;
    readonly dims: number;
    readonly rank: number;
}
"#;
