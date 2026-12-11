# Reproducibility code (Hinnamnor AIWP ensemble ESA)

| File                                            | Content                                                                    |
| ----------------------------------------------- | -------------------------------------------------------------------------- |
| 1_Inference/inference_ENS_6h.ipynb              | Pangu-Weather initial-condition perturbation  and 6-h iterative inference |
| 1_Inference/run_gencast.py                      | GenCast 0.25 deg ensemble forecasts                                        |
| 2_Tracking_ESA/TC_track_and_vortex_remove.ipynb | Pangu-Weather TC tracking (tc_finder), vortex removal and steering wind    |
| 2_Tracking_ESA/TIGGE_Tracking_ESA.ipynb         | ECMWF ensemble (TIGGE) tracking, vortex removal, steering wind and ESA     |
| 2_Tracking_ESA/Hinnamnor_Pangu_Figures.ipynb    | ESA for Pangu-Weather, and Figures 1b, 1e, 3, 5a–c, 6a, S5a–d, S6a |
| 2_Tracking_ESA/Hinnamnor_GenCast_Figures.ipynb  | GenCast tracking, vortex removal, steering wind and ESA, and Figures 1c, 1f, 4, 5d–f, 6b, S5e–h, S6b |
| lib/tool/ty_pkg.py                              | tc_finder (TC tracker) and WindFieldSolver (vortex removal)                |
| lib/tool/ESA.py                                 | Pangu-Weather data preprocessing                                           |
| lib/draw/colormap.py                            | plotting helpers                                                           |

## Required packages

| Step | Packages |
| ---- | -------- |
| 1_Inference/inference_ENS_6h.ipynb | numpy, onnxruntime-gpu, torch (imported only to load the CUDA libraries for onnxruntime) |
| 1_Inference/run_gencast.py | numpy, xarray, jax, dm-haiku, google-cloud-storage, graphcast (https://github.com/google-deepmind/graphcast) |
| 2_Tracking_ESA/*.ipynb, lib/ | numpy, pandas, xarray, scipy, scikit-learn, numba, dask, joblib, metpy, matplotlib, cartopy, tcmarkers, tqdm |

