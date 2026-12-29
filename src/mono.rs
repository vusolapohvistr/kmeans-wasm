//! Exact algebraic-geometry and order-statistic primitives for 1D mono-tensors.
//!
//! In 1D, Euclidean Voronoi cells are contiguous intervals, pairwise absolute
//! distances satisfy a linear prefix-sum identity, and exact k-means WCSS
//! satisfies the Monge / quadrangle inequality.

use crate::tensor::Float;

#[inline(always)]
fn assigns_left(x: f64, ca: f64, ia: usize, cb: f64, ib: usize) -> bool {
    let da = (x - ca) * (x - ca);
    let db = (x - cb) * (x - cb);
    da < db || (da == db && ia < ib)
}

fn sorted_unique_centroids<T: Float>(centroids: &[T]) -> Vec<(f64, usize)> {
    let mut active: Vec<(f64, usize)> = centroids
        .iter()
        .enumerate()
        .map(|(i, v)| (v.to_f64(), i))
        .collect();
    active.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut dedup: Vec<(f64, usize)> = Vec::with_capacity(active.len());
    for (val, idx) in active {
        if let Some(last) = dedup.last_mut()
            && last.0 == val
        {
            if idx < last.1 {
                last.1 = idx;
            }
            continue;
        }
        dedup.push((val, idx));
    }
    dedup
}

fn compute_voronoi_bounds(sorted_x: &[f64], active: &[(f64, usize)], bounds: &mut [usize]) {
    let n = sorted_x.len();
    let m = active.len();
    bounds[0] = 0;
    bounds[m] = n;
    for i in 0..m - 1 {
        let (ca, ia) = active[i];
        let (cb, ib) = active[i + 1];
        let mid = ca + 0.5 * (cb - ca);
        let mut b = sorted_x.partition_point(|&x| if ia < ib { x <= mid } else { x < mid });
        while b > bounds[i] && !assigns_left(sorted_x[b - 1], ca, ia, cb, ib) {
            b -= 1;
        }
        while b < n && assigns_left(sorted_x[b], ca, ia, cb, ib) {
            b += 1;
        }
        bounds[i + 1] = b.max(bounds[i]);
    }
}

/// Maps any finite IEEE-754 `f64` to a strictly order-preserving `u64` key
/// (with `-0.0` canonicalized to `+0.0` for consistent ordering).
#[inline(always)]
fn f64_to_sortable_u64(x: f64) -> u64 {
    let bits = if x == 0.0 { 0u64 } else { x.to_bits() };
    let mask = if (bits >> 63) != 0 { !0u64 } else { 1u64 << 63 };
    bits ^ mask
}

/// Stable `O(N)` LSB radix sort over finite `f64` values with constant-byte pass skipping.
fn radix_sort_f64_order(points: &[f64], weights: Option<&[f64]>) -> Vec<(f64, f64, u32)> {
    let n = points.len();
    let mut keys_a = vec![0u64; n];
    let mut keys_b = vec![0u64; n];
    let mut idxs_a = vec![0u32; n];
    let mut idxs_b = vec![0u32; n];
    let mut counts = [[0u32; 256]; 8];
    for (i, &x) in points.iter().enumerate() {
        let k = f64_to_sortable_u64(x);
        keys_a[i] = k;
        idxs_a[i] = i as u32;
        counts[0][(k & 0xff) as usize] += 1;
        counts[1][((k >> 8) & 0xff) as usize] += 1;
        counts[2][((k >> 16) & 0xff) as usize] += 1;
        counts[3][((k >> 24) & 0xff) as usize] += 1;
        counts[4][((k >> 32) & 0xff) as usize] += 1;
        counts[5][((k >> 40) & 0xff) as usize] += 1;
        counts[6][((k >> 48) & 0xff) as usize] += 1;
        counts[7][((k >> 56) & 0xff) as usize] += 1;
    }
    let mut from_a = true;
    for (pass, pass_counts) in counts.iter().enumerate() {
        let shift = pass * 8;
        let sample = if from_a { keys_a[0] } else { keys_b[0] };
        let first_b = ((sample >> shift) & 0xff) as usize;
        if pass_counts[first_b] as usize == n {
            continue;
        }
        let mut offs = [0u32; 256];
        let mut sum = 0u32;
        for (o, &c) in offs.iter_mut().zip(pass_counts) {
            *o = sum;
            sum += c;
        }
        if from_a {
            for (&k, &idx) in keys_a.iter().zip(&idxs_a) {
                let b = ((k >> shift) & 0xff) as usize;
                let pos = offs[b] as usize;
                offs[b] += 1;
                keys_b[pos] = k;
                idxs_b[pos] = idx;
            }
        } else {
            for (&k, &idx) in keys_b.iter().zip(&idxs_b) {
                let b = ((k >> shift) & 0xff) as usize;
                let pos = offs[b] as usize;
                offs[b] += 1;
                keys_a[pos] = k;
                idxs_a[pos] = idx;
            }
        }
        from_a = !from_a;
    }
    let idxs = if from_a { &idxs_a } else { &idxs_b };
    idxs.iter()
        .map(|&idx| {
            let i = idx as usize;
            (points[i], weights.map_or(1.0, |ws| ws[i]), idx)
        })
        .collect()
}

/// Exact 1D Lloyd k-means in `O(N log N + I * k log N)` via sorted order statistics
/// and centered prefix sums (or `O(N)` radix sort for `n >= 1024`).
/// Returns `None` if coordinates or weights are unsafe.
pub fn kmeans_1d_lloyd_f64(
    points: &[f64],
    centroids: &mut [f64],
    weights: Option<&[f64]>,
    max_iter: usize,
    convergence_threshold: f64,
    round_f32: bool,
) -> Option<(usize, Vec<u32>)> {
    let n = points.len();
    if n == 0 || centroids.is_empty() {
        return None;
    }
    if centroids.iter().any(|v| !v.is_finite()) {
        return None;
    }
    if let Some(ws) = weights
        && (ws.len() != n || ws.iter().any(|&w| !w.is_finite() || w < 0.0))
    {
        return None;
    }

    let order: Vec<(f64, f64, u32)> = if n >= 1024 && points.iter().all(|v| v.is_finite()) {
        radix_sort_f64_order(points, weights)
    } else {
        let mut ord: Vec<(f64, f64, u32)> = points
            .iter()
            .enumerate()
            .map(|(i, &x)| (x, weights.map_or(1.0, |ws| ws[i]), i as u32))
            .collect();
        ord.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
        ord
    };

    let min_x = order[0].0;
    let max_x = order[n - 1].0;
    if !min_x.is_finite() || !max_x.is_finite() || !(max_x - min_x).is_finite() {
        return None;
    }
    let mid_shift = 0.5 * (min_x + max_x);
    let shift = if mid_shift.is_finite() {
        mid_shift
    } else {
        0.0
    };

    let mut sorted_x = Vec::with_capacity(n);
    let mut orig_idx = Vec::with_capacity(n);
    let mut pref_w = Vec::with_capacity(n + 1);
    let mut pref_wx = Vec::with_capacity(n + 1);
    pref_w.push(0.0);
    pref_wx.push(0.0);
    let mut acc_w = 0.0f64;
    let mut acc_wx = 0.0f64;
    for (x, w, idx) in order {
        sorted_x.push(x);
        orig_idx.push(idx);
        acc_w += w;
        acc_wx += w * (x - shift);
        pref_w.push(acc_w);
        pref_wx.push(acc_wx);
    }

    let mut last_active: Vec<(f64, usize)> = Vec::new();
    let mut last_bounds: Vec<usize> = Vec::new();
    let mut iterations = 0usize;

    if max_iter == 0 {
        last_active = sorted_unique_centroids(centroids);
        last_bounds.resize(last_active.len() + 1, 0);
        compute_voronoi_bounds(&sorted_x, &last_active, &mut last_bounds);
    }

    while iterations < max_iter {
        let active = sorted_unique_centroids(centroids);
        let m = active.len();
        let mut bounds = vec![0usize; m + 1];
        compute_voronoi_bounds(&sorted_x, &active, &mut bounds);

        let mut total_sq = 0.0f64;
        let mut any_changed = false;
        for (i, &(old_c, orig_c)) in active.iter().enumerate() {
            let lo = bounds[i];
            let hi = bounds[i + 1];
            let cnt = pref_w[hi] - pref_w[lo];
            if cnt <= 0.0 {
                continue;
            }
            let mut next = shift + (pref_wx[hi] - pref_wx[lo]) / cnt;
            if round_f32 {
                next = f64::from(next as f32);
            }
            let diff = next - old_c;
            total_sq += diff * diff;
            if next != old_c {
                any_changed = true;
            }
            centroids[orig_c] = next;
        }

        last_active = active;
        last_bounds = bounds;

        if total_sq < convergence_threshold {
            break;
        }
        if !any_changed {
            iterations = max_iter;
            break;
        }
        iterations += 1;
    }

    let mut assignments = vec![0u32; n];
    for (i, &(_, orig_c)) in last_active.iter().enumerate() {
        let c = orig_c as u32;
        for &oi in &orig_idx[last_bounds[i]..last_bounds[i + 1]] {
            assignments[oi as usize] = c;
        }
    }
    Some((iterations, assignments))
}

/// Exact `O(N log k)` 1D nearest-centroid assignment with lowest-index tie-breaking.
pub fn assign_1d_bisect<T: Float>(data: &[T], centroids: &[T]) -> Vec<u32> {
    let n = data.len();
    if n == 0 || centroids.is_empty() {
        return Vec::new();
    }
    let active = sorted_unique_centroids(centroids);
    let m = active.len();
    if m == 1 {
        return vec![active[0].1 as u32; n];
    }

    let mut mids = Vec::with_capacity(m - 1);
    for pair in active.windows(2) {
        let ca = pair[0].0;
        let cb = pair[1].0;
        mids.push(ca + 0.5 * (cb - ca));
    }

    let mut out = Vec::with_capacity(n);
    for &v in data {
        let x = v.to_f64();
        let pos = mids.partition_point(|&mid| mid < x);
        let lo = pos.saturating_sub(1);
        let hi = (pos + 1).min(m - 1);
        let mut best_idx = active[lo].1;
        let da = x - active[lo].0;
        let mut best_d2 = da * da;
        for &(cval, cidx) in &active[lo + 1..=hi] {
            let d = x - cval;
            let d2 = d * d;
            if d2 < best_d2 || (d2 == best_d2 && cidx < best_idx) {
                best_d2 = d2;
                best_idx = cidx;
            }
        }
        out.push(best_idx as u32);
    }
    out
}

/// Exact `O(m log m + m * k)` 1D mean silhouette score via sorted cluster buckets,
/// centered prefix sums, and monotone two-pointer cursors.
pub fn silhouette_1d<T: Float>(
    data: &[T],
    sample_indices: &[usize],
    dense: &[usize],
    counts: &[usize],
) -> f64 {
    let m = sample_indices.len();
    let active_k = counts.len();
    if m < 2 || active_k < 2 {
        return 0.0;
    }

    let mut sorted: Vec<(f64, usize)> = sample_indices
        .iter()
        .zip(dense)
        .map(|(&idx, &c)| (data[idx].to_f64(), c))
        .collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let min_x = sorted[0].0;
    let max_x = sorted[m - 1].0;
    let mid_shift = 0.5 * (min_x + max_x);
    let shift = if mid_shift.is_finite() {
        mid_shift
    } else {
        0.0
    };

    let mut buckets: Vec<Vec<f64>> = counts.iter().map(|&c| Vec::with_capacity(c)).collect();
    let mut prefs: Vec<Vec<f64>> = counts
        .iter()
        .map(|&c| {
            let mut v = Vec::with_capacity(c + 1);
            v.push(0.0);
            v
        })
        .collect();
    for &(x, c) in &sorted {
        buckets[c].push(x);
        let prev = *prefs[c].last().expect("initialized with 0.0");
        prefs[c].push(prev + (x - shift));
    }

    let mut ptr = vec![0usize; active_k];
    let mut total_score = 0.0f64;

    for &(x, ci) in &sorted {
        for c in 0..active_k {
            let b = &buckets[c];
            let p = &mut ptr[c];
            while *p < b.len() && b[*p] <= x {
                *p += 1;
            }
        }
        if counts[ci] <= 1 {
            continue;
        }
        let xs = x - shift;
        let len_i = buckets[ci].len();
        let r_i = ptr[ci];
        let sum_i = ((2 * r_i as isize - len_i as isize) as f64 * xs + prefs[ci][len_i]
            - 2.0 * prefs[ci][r_i])
            .max(0.0);
        let a = sum_i / (counts[ci] - 1) as f64;

        let mut b_min = f64::INFINITY;
        for c in 0..active_k {
            if c == ci || counts[c] == 0 {
                continue;
            }
            let len_c = buckets[c].len();
            let r_c = ptr[c];
            let sum_c = ((2 * r_c as isize - len_c as isize) as f64 * xs + prefs[c][len_c]
                - 2.0 * prefs[c][r_c])
                .max(0.0);
            let mean_d = sum_c / counts[c] as f64;
            if mean_d < b_min {
                b_min = mean_d;
            }
        }
        let denom = a.max(b_min);
        if denom > 0.0 && b_min.is_finite() {
            total_score += (b_min - a) / denom;
        }
    }

    total_score / m as f64
}

#[allow(clippy::too_many_arguments)]
fn solve_dc(
    lo: usize,
    hi: usize,
    opt_lo: usize,
    opt_hi: usize,
    min_j: usize,
    prev_dp: &[f64],
    cur_dp: &mut [f64],
    split_row: &mut [usize],
    cost: &impl Fn(usize, usize) -> f64,
) {
    if lo > hi {
        return;
    }
    let mid = lo + (hi - lo) / 2;
    let start_j = opt_lo.max(min_j);
    let end_j = opt_hi.min(mid);
    let mut best_cost = f64::INFINITY;
    let mut best_j = start_j;
    for j in start_j..=end_j {
        let cand = prev_dp[j - 1] + cost(j, mid);
        if cand < best_cost {
            best_cost = cand;
            best_j = j;
        }
    }
    cur_dp[mid] = best_cost;
    split_row[mid] = best_j;

    if mid > lo {
        solve_dc(
            lo,
            mid - 1,
            opt_lo,
            best_j,
            min_j,
            prev_dp,
            cur_dp,
            split_row,
            cost,
        );
    }
    if mid < hi {
        solve_dc(
            mid + 1,
            hi,
            best_j,
            opt_hi,
            min_j,
            prev_dp,
            cur_dp,
            split_row,
            cost,
        );
    }
}

/// Provably globally optimal 1D k-means via degree-2 mono-tensor moments `(W, P1, P2)`
/// and Monge divide-and-conquer dynamic programming in `O(k * U log U)`.
pub fn kmeans_1d_optimal(data: &[f64], k: usize) -> (Vec<f64>, Vec<u32>) {
    let n = data.len();
    if n == 0 || k == 0 {
        return (Vec::new(), Vec::new());
    }

    let mut order: Vec<(f64, u32)> = data
        .iter()
        .enumerate()
        .map(|(i, &x)| (x, i as u32))
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut unique_x: Vec<f64> = Vec::with_capacity(n);
    let mut unique_w: Vec<f64> = Vec::with_capacity(n);
    let mut orig_group: Vec<usize> = Vec::with_capacity(n);
    for &(x, _) in &order {
        if let Some(&last) = unique_x.last()
            && last == x
        {
            *unique_w.last_mut().expect("aligned with unique_x") += 1.0;
        } else {
            unique_x.push(x);
            unique_w.push(1.0);
        }
        orig_group.push(unique_x.len() - 1);
    }
    let u = unique_x.len();

    if k == 1 {
        let min_x = unique_x[0];
        let max_x = unique_x[u - 1];
        let shift = if (max_x - min_x).is_finite() {
            0.5 * (min_x + max_x)
        } else {
            0.0
        };
        let sum: f64 = unique_x
            .iter()
            .zip(&unique_w)
            .map(|(&x, &w)| w * (x - shift))
            .sum();
        let mean = shift + sum / n as f64;
        return (vec![mean], vec![0u32; n]);
    }

    if u <= k {
        let mut centroids = unique_x.clone();
        centroids.resize(k, *unique_x.last().expect("u >= 1"));
        let mut idxs = vec![0u32; n];
        for (sorted_i, &(_, oi)) in order.iter().enumerate() {
            idxs[oi as usize] = orig_group[sorted_i] as u32;
        }
        return (centroids, idxs);
    }

    let min_x = unique_x[0];
    let max_x = unique_x[u - 1];
    let shift = if (max_x - min_x).is_finite() && (0.5 * (min_x + max_x)).is_finite() {
        0.5 * (min_x + max_x)
    } else {
        0.0
    };

    let mut pw = Vec::with_capacity(u + 1);
    let mut p1 = Vec::with_capacity(u + 1);
    let mut p2 = Vec::with_capacity(u + 1);
    pw.push(0.0);
    p1.push(0.0);
    p2.push(0.0);
    let (mut aw, mut a1, mut a2) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &w) in unique_x.iter().zip(&unique_w) {
        let xs = x - shift;
        aw += w;
        a1 += w * xs;
        a2 += w * xs * xs;
        pw.push(aw);
        p1.push(a1);
        p2.push(a2);
    }

    let cost = |a: usize, b: usize| -> f64 {
        let w = pw[b + 1] - pw[a];
        let s1 = p1[b + 1] - p1[a];
        let s2 = p2[b + 1] - p2[a];
        (s2 - (s1 * s1) / w).max(0.0)
    };

    let mut prev_dp = vec![0.0f64; u];
    let mut cur_dp = vec![f64::INFINITY; u];
    let mut splits = vec![0usize; k * u];
    for (j, slot) in prev_dp.iter_mut().enumerate() {
        *slot = cost(0, j);
    }
    for c in 1..k {
        cur_dp.fill(f64::INFINITY);
        let split_row = &mut splits[c * u..(c + 1) * u];
        solve_dc(
            c,
            u - 1,
            c,
            u - 1,
            c,
            &prev_dp,
            &mut cur_dp,
            split_row,
            &cost,
        );
        std::mem::swap(&mut prev_dp, &mut cur_dp);
    }

    let mut group_cluster = vec![0u32; u];
    let mut centroids = vec![0.0f64; k];
    let mut end = u - 1;
    for c in (0..k).rev() {
        let start = if c == 0 { 0 } else { splits[c * u + end] };
        let w = pw[end + 1] - pw[start];
        let s1 = p1[end + 1] - p1[start];
        centroids[c] = shift + s1 / w;
        for slot in &mut group_cluster[start..=end] {
            *slot = c as u32;
        }
        end = start.saturating_sub(1);
    }

    let mut idxs = vec![0u32; n];
    for (sorted_i, &(_, oi)) in order.iter().enumerate() {
        idxs[oi as usize] = group_cluster[orig_group[sorted_i]];
    }
    (centroids, idxs)
}

#[cfg(test)]
mod tests {
    use super::radix_sort_f64_order;

    #[test]
    fn radix_sort_handles_extremes_subnormals_signed_zeros_and_ties() {
        let pts = vec![
            1e100,
            42.0,
            f64::from_bits(1),
            -0.0,
            0.0,
            -f64::from_bits(1),
            -1e100,
            42.0,
            -1.0,
            1.0,
        ];
        let got = radix_sort_f64_order(&pts, None);
        let vals: Vec<f64> = got.iter().map(|t| t.0).collect();
        let idxs: Vec<u32> = got.iter().map(|t| t.2).collect();
        assert_eq!(
            vals,
            vec![
                -1e100,
                -1.0,
                -f64::from_bits(1),
                -0.0,
                0.0,
                f64::from_bits(1),
                1.0,
                42.0,
                42.0,
                1e100,
            ]
        );
        // Stability: earlier index stays earlier for signed zeros and duplicate 42.0.
        assert_eq!(idxs[3], 3);
        assert_eq!(idxs[4], 4);
        assert_eq!(idxs[7], 1);
        assert_eq!(idxs[8], 7);
    }
}
