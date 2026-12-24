# autoprize-matrix-multiplication

My SGEMM kernel iterations for the [AutoPrize](https://autoprize.org) matrix multiplication challenge.

Everything here is single-threaded C targeting AMD EPYC 7763 (Zen 3, AVX2 + FMA), compiled with `cc -O3 -march=native -ffast-math`.

## Layout

Each matrix size track lives on its own branch, and each iteration is in its own folder (`v1`, `v2`, ...):

- `n0` — non-power-of-two / general shapes (`v1`–`v8`)
- `n8` — 8x8 (`v1`–`v6`)
- `n16` — 16x16 (`v1`–`v8`)
- `n32` — 32x32 (`v1`–`v10`)
- `n64` — 64x64 (`v1`–`v12`)
- `n128` — 128x128 (`v1`–`v9`)
- `n256` — 256x256 (`v1`–`v11`)
- `n512` — 512x512 (`v1`–`v14`)
- `n1024` — 1024x1024 (`v1`–`v25`)
- `n2048` — 2048x2048 (`v1`–`v10`)

Switch to any branch to browse the versions for that track.
