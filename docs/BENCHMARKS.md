# Benchmarks

Full reference benchmark tables for `kmeans-wasm`. See [README.md](../README.md) for the short summary and [API.md](./API.md) for usage details.

## Methodology

The reference tables come from the release WebAssembly build on Node.js 26.10.0,
measured as a median of eight calls after two warm-ups in one harness run. The
smallest rows are the noisiest because fixed overhead is a large share.

`skmeans` has no convergence threshold. The RGB and vector tables therefore give
both libraries no early exit, which is the conservative direction for
`kmeans_rgb`: in normal use it stops sooner. The real-image table gives
`skmeans` one measured run after one warm-up because it costs seconds per image;
every column is a full-image measurement, so the columns are comparable.

## Reference RGB results

100 maximum iterations.

| Test | Pixels | Colors | `kmeans_rgb` | `skmeans` | Speed-up |
| --- | ---: | ---: | ---: | ---: | ---: |
| RGB random pixels | 1,000 | 2 | 0.21 ms | 0.57 ms | 2.7× |
| RGB random pixels | 10,000 | 4 | 3.76 ms | 17.01 ms | 4.5× |
| RGB random pixels | 10,000 | 16 | 7.66 ms | 59.84 ms | 7.8× |
| RGB random pixels | 100,000 | 2 | 21.15 ms | 41.82 ms | 2.0× |
| RGB random pixels | 100,000 | 8 | 49.56 ms | 232.18 ms | 4.7× |
| RGB random pixels | 100,000 | 32 | 138.29 ms | 1357.42 ms | 9.8× |

## Reference general vector-space results

Same setup, over points of varying dimension and cluster count.

| Points | Dimensions | Clusters | `kmeans` | `kmeans_rgb` | `skmeans` | Speed-up | Packed speed-up |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 3 | 2 | 0.38 ms | 0.15 ms | 0.39 ms | 1.0× | 2.5× |
| 10,000 | 3 | 2 | 2.80 ms | 1.68 ms | 4.16 ms | 1.5× | 1.7× |
| 10,000 | 3 | 10 | 6.20 ms | 5.22 ms | 69.42 ms | 11.2× | 1.2× |
| 10,000 | 3 | 50 | 14.80 ms | 12.00 ms | 262.88 ms | 17.8× | 1.2× |
| 100,000 | 3 | 10 | 96.72 ms | 84.85 ms | 780.39 ms | 8.1× | 1.1× |
| 10,000 | 10 | 10 | 21.67 ms | — | 254.37 ms | 11.7× | — |
| 10,000 | 50 | 10 | 64.98 ms | — | 1192.12 ms | 18.3× | — |
| 10,000 | 50 | 50 | 113.09 ms | — | 4761.27 ms | 42.1× | — |

`Speed-up` is `skmeans` divided by `kmeans`. `Packed speed-up` is `kmeans`
divided by `kmeans_rgb` on the same three-dimensional points. Random points are
99.7% distinct, so the packed path saves the boundary copy rather than the
clustering work.

## Reference real-image results

Every column is a full-image measurement of the same pixels.

| Image | Pixels | Distinct | Colors | `kmeans_rgb` | `kmeans_rgba` | `skmeans` | Speed-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| blue-marble | 922,560 | 6.2% | 8 | 11.30 ms | 52.95 ms | 5207.43 ms | 460.9× |
| blue-marble | 922,560 | 6.2% | 16 | 21.10 ms | 86.09 ms | 11490.72 ms | 544.6× |
| blue-marble | 922,560 | 6.2% | 32 | 34.00 ms | 92.07 ms | 12862.42 ms | 378.3× |
| blue-marble | 922,560 | 6.2% | 64 | 62.79 ms | 108.36 ms | 24949.75 ms | 397.3× |
| city | 307,200 | 45.8% | 8 | 35.12 ms | 138.05 ms | 729.72 ms | 20.8× |
| city | 307,200 | 45.8% | 16 | 63.59 ms | 181.68 ms | 2315.95 ms | 36.4× |
| city | 307,200 | 45.8% | 32 | 102.92 ms | 214.61 ms | 4408.22 ms | 42.8× |
| city | 307,200 | 45.8% | 64 | 176.77 ms | 271.26 ms | 8533.20 ms | 48.3× |
| coast | 307,200 | 30.5% | 8 | 14.32 ms | 83.99 ms | 1097.83 ms | 76.7× |
| coast | 307,200 | 30.5% | 16 | 39.65 ms | 110.23 ms | 1563.21 ms | 39.4× |
| coast | 307,200 | 30.5% | 32 | 67.81 ms | 156.02 ms | 4333.85 ms | 63.9× |
| coast | 307,200 | 30.5% | 64 | 118.35 ms | 212.37 ms | 7839.63 ms | 66.2× |
| harbour | 307,200 | 36.6% | 8 | 20.71 ms | 82.89 ms | 903.88 ms | 43.6× |
| harbour | 307,200 | 36.6% | 16 | 40.80 ms | 116.52 ms | 1889.05 ms | 46.3× |
| harbour | 307,200 | 36.6% | 32 | 76.58 ms | 169.85 ms | 4231.62 ms | 55.3× |
| harbour | 307,200 | 36.6% | 64 | 138.89 ms | 211.31 ms | 7882.79 ms | 56.8× |

## Reference e-means results

Lloyd is 100 iterations with no early convergence. e-means is five passes with
the default batch and step laws. Both sides are seeded from the same stream
before every call, so their initial centroids match. MSE is the weighted mean
squared nearest-palette distance over distinct colors, which is also the mean
over pixels.

| Image | Pixels | Colors | Lloyd MSE | e-means MSE | MSE ratio | `kmeans_rgb` | `emeans_rgb` | Speed-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| blue-marble | 922,560 | 8 | 272.84 | 221.00 | 0.810 | 10.31 ms | 8.93 ms | 1.2× |
| blue-marble | 922,560 | 16 | 103.46 | 95.65 | 0.925 | 20.72 ms | 10.48 ms | 2.0× |
| blue-marble | 922,560 | 32 | 56.08 | 50.25 | 0.896 | 34.92 ms | 12.05 ms | 2.9× |
| city | 307,200 | 8 | 958.12 | 958.06 | 1.000 | 25.41 ms | 16.53 ms | 1.5× |
| city | 307,200 | 16 | 497.16 | 485.54 | 0.977 | 60.27 ms | 18.51 ms | 3.3× |
| city | 307,200 | 32 | 270.24 | 267.15 | 0.989 | 100.63 ms | 21.98 ms | 4.6× |
| coast | 307,200 | 8 | 713.09 | 713.12 | 1.000 | 18.12 ms | 10.94 ms | 1.7× |
| coast | 307,200 | 16 | 348.70 | 348.46 | 0.999 | 37.82 ms | 12.33 ms | 3.1× |
| coast | 307,200 | 32 | 226.84 | 204.96 | 0.904 | 67.26 ms | 15.13 ms | 4.4× |
| harbour | 307,200 | 8 | 1062.40 | 1062.43 | 1.000 | 19.81 ms | 13.68 ms | 1.4× |
| harbour | 307,200 | 16 | 492.09 | 492.11 | 1.000 | 45.45 ms | 14.95 ms | 3.0× |
| harbour | 307,200 | 32 | 256.51 | 250.03 | 0.975 | 77.75 ms | 18.48 ms | 4.2× |

Median five-epoch speed-up is about `3.0x` (range `1.2x` to `4.6x`); three epochs
are faster, around `4.3x` median.

## Reference mapping results

The baseline is a per-pixel search over the palette, memoised by packed color.
Both columns are byte-identical on every row.

Median of eight measured calls after two warm-ups, one harness run.

| Image | Pixels | Distinct | Colors | `apply_palette` | JavaScript loop | Speed-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| blue-marble | 922,560 | 6.2% | 8 | 8.62 ms | 31.90 ms | 3.70× |
| blue-marble | 922,560 | 6.2% | 16 | 7.92 ms | 20.15 ms | 2.54× |
| blue-marble | 922,560 | 6.2% | 32 | 11.73 ms | 23.99 ms | 2.05× |
| blue-marble | 922,560 | 6.2% | 64 | 13.44 ms | 29.51 ms | 2.20× |
| city | 307,200 | 45.8% | 8 | 2.63 ms | 16.27 ms | 6.18× |
| city | 307,200 | 45.8% | 16 | 2.42 ms | 19.42 ms | 8.04× |
| city | 307,200 | 45.8% | 32 | 3.70 ms | 26.58 ms | 7.19× |
| city | 307,200 | 45.8% | 64 | 3.44 ms | 35.38 ms | 10.28× |
| coast | 307,200 | 30.5% | 8 | 2.56 ms | 9.98 ms | 3.89× |
| coast | 307,200 | 30.5% | 16 | 2.69 ms | 12.46 ms | 4.64× |
| coast | 307,200 | 30.5% | 32 | 3.11 ms | 16.07 ms | 5.17× |
| coast | 307,200 | 30.5% | 64 | 3.58 ms | 23.58 ms | 6.58× |
| harbour | 307,200 | 36.6% | 8 | 1.47 ms | 12.72 ms | 8.63× |
| harbour | 307,200 | 36.6% | 16 | 2.03 ms | 11.90 ms | 5.87× |
| harbour | 307,200 | 36.6% | 32 | 2.45 ms | 16.39 ms | 6.68× |
| harbour | 307,200 | 36.6% | 64 | 2.92 ms | 23.61 ms | 8.08× |

For RGB palettes with `k <= 256` and at least `1,024` pixels, `apply_palette`
uses a 2-level lazy `16³ → 32³` exact integer Voronoi cell grid, avoiding hash
tables and remaining fast even on >95% distinct uniform input.

## Reproducing

Each harness rebuilds the Node target from the current working tree before running:

```sh
npm run bench:rgb
npm run bench:kmeans
npm run bench:emeans
```
