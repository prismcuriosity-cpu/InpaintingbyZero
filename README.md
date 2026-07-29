# BraTS 2026 Task 4 — Local Synthesis (inpainting)

`BraTS_Inpainting_All_In_One.ipynb` is the whole pipeline in one Jupyter notebook: every module
of the original `brats_inpaint2` package is inlined as a cell, in dependency order. There is
nothing to install as a package, no `PYTHONPATH` to set, and no `python -m` invocation.

## Quick start (Anaconda)

```
conda create -n brats-inpaint2 python=3.11 -y
conda activate brats-inpaint2
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install monai einops nibabel numpy scipy pyyaml tensorboard matplotlib scikit-image tqdm jupyter
python -m ipykernel install --user --name brats-inpaint2
jupyter notebook BraTS_Inpainting_All_In_One.ipynb
```

The `cu128` index matters on an RTX 5090 — Blackwell is `sm_120`, and a default `pip install
torch` can pull a cu121 build that dies at the first kernel launch. `einops` is required even
though MONAI declares it optional: `SwinTransformer.proj_out` calls `rearrange`
unconditionally.

## Then, in the notebook

1. Edit the paths in **§0 User settings**.
2. `Cell ▸ Run All` down to the *Drivers* section — those cells only define things.
3. Run `run_smoke_test()`. Two minutes, synthetic data, exercises prep → pool → train →
   validate → figures → predict end to end. Do this before spending a GPU-day.
4. Then the real run: `run_prep` / `run_pool` once, then `run_train`, `run_validate`,
   `run_figures`, `run_predict`.

| driver | does |
|---|---|
| `run_smoke_test()` | fake data → full pipeline, ~2 min, no real data needed |
| `run_prep(cfg)` | NIfTI → memory-mapped float16 cache (~26 GB for 1251 cases) |
| `run_pool(cfg)` | mask shape pool for the online generator |
| `run_train(cfg)` | training + periodic validation + checkpoints |
| `run_validate(cfg)` | healthy-mask SSIM / PSNR / MSE, median [IQR] |
| `run_figures(cfg)` | 3-plane qualitative panels |
| `run_predict(cfg, …)` | challenge submission NIfTIs |
| `run_analyze([...])` | ablation table, stratification, Wilcoxon + Holm |

Configs come from `make_config(preset, **overrides)` — the thirteen `configs/*.yaml` files are
inlined as presets with the same `_base_` inheritance, so `make_config("final", fold=1,
batch_size=1)` replaces the old `--config configs/final.yaml --set fold=1 batch_size=1`.

## Notebook-specific defaults

Notebook-defined classes and functions cannot be pickled for `multiprocessing` spawn, so:

* `PREP_WORKERS = 1` — `build_cache` runs sequentially.
* `NUM_WORKERS = 0` — in-process data loading. Raise it on Linux/macOS; leave it at 0 on
  Windows.
* TensorBoard is optional — logging no-ops if it is not installed rather than raising.

The numerical code is otherwise the package source unchanged, with the `from .module import …`
lines removed because everything now shares one namespace.

## Verified

Executed end to end on CPU with synthetic data: prep, shape pool, training (both the plain
reconstruction path and stage-2 GAN + tissue head + deep supervision + wavelet + FFC + boundary
refine), validation, figures, submission writing, and the analysis helpers. GPU throughput and
real-data numbers are untested here.
