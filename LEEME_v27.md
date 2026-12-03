# v2.7 – Analyses added during peer review (BSPC, first revision)

No model was retrained. All analyses use the archived predictions of releases v2.2–v2.6.

## Scripts
- `analisis_revisores.py` – reviewer-requested analyses from the saved predictions:
  - R1: held-out cohort after excluding candidate near-duplicates (60 reviewed pairs; 1,000 most similar pairs) → Table S14
  - R2: lesion-level AUC (mean image score per lesion) on the held-out cohort and the repeated splits → Table S16
  - R3: repeated splits after excluding test lesions of the original validation partition → Table S13
  - R4: AUC by subgroup (single- vs multi-image lesions; reference standard of benign lesions) → Table S15
  - Usage: `python analisis_revisores.py <data_dir>` (data_dir contains `confirmacion/`, `resultados_v3/`, the v2 prediction files, `HAM10000_metadata.csv`, and `pares_top1000.csv`).
- `costo_computacional.py` – parameters, GFLOPs, CPU latency and memory of each architecture (Table 10). Run in the folder of `modelos_v3.py`: `python costo_computacional.py`.

## Outputs
- `analisis_revisores/` – CSV files and `resumen_revisores.txt`.
- `costo_computacional.csv`, `costo_computacional.txt` – measured on AMD Ryzen 9 9950X3D (16 cores/32 threads), Windows 10, Python 3.11.9, TensorFlow 2.21.0.
