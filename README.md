# RSNA Intracranial Hemorrhage Detection

A production-quality, Kaggle-ready PyTorch medical imaging deep learning pipeline for slice-level multi-label classification of intracranial hemorrhage from non-contrast head CT DICOM scans.

---

## Project Objective

Given an axial non-contrast brain CT slice in DICOM format, predict six calibrated probabilities corresponding to the five intracranial hemorrhage subtypes and the aggregate indicator:

1. `epidural`
2. `intraparenchymal`
3. `intraventricular`
4. `subarachnoid`
5. `subdural`
6. `any`

---

## Dataset Requirements

- **Competition / Dataset:** RSNA Intracranial Hemorrhage Detection (`rsna-intracranial-hemorrhage-detection` on Kaggle).
- **Expected Files (auto-discovered under `/kaggle/input/`, `RSNA_DATA_DIR`, or `./data`):**
  - `stage_2_train.csv` (or `stage_1_train.csv` / `train.csv`)
  - `stage_2_train/` DICOM directory or `stage_2_train.zip`
  - Optional for competition test inference: `stage_2_test/` (or `stage_2_test.zip`) and `stage_2_sample_submission.csv`
- **Storage Policy:** The notebook uses bounded breadth-first discovery (`max_depth=4`, handling `/kaggle/input/competitions/<slug>/...` nesting) and indexes DICOMs in place without extracting 400+ GB archives into `/kaggle/working`.

---

## Kaggle Setup Instructions

1. Create a new Kaggle Notebook and upload [`RSNA_Intracranial_Hemorrhage_Detection.ipynb`](./RSNA_Intracranial_Hemorrhage_Detection.ipynb).
2. Accept the competition rules and click **+ Add Input** to attach the **RSNA Intracranial Hemorrhage Detection** competition dataset.
3. Under **Notebook Settings**:
   - **Accelerator:** Select **GPU T4 x2** (recommended; automatic `nn.DataParallel` supported) or **GPU T4** / **P100**.
   - **Internet:** Keep **ON** so Section 4 can auto-install compressed DICOM codecs (`python-gdcm`, `pylibjpeg`, `pylibjpeg-libjpeg`) and download ImageNet pretrained weights. For offline runs, set `ALLOW_PIP_INSTALL = False` in Section 4, attach codec wheels, and provide `cfg.pretrained_weights_path` in Section 5.
4. **Optional Smoke Test:** To verify the entire pipeline quickly on a small subset (`4,000` train / `1,000` val / `2` epochs), set `smoke_test: bool = True` inside `ProjectConfig` (Section 5). Keep `smoke_test: bool = False` for full training.

---

## GPU & Resource Requirements

- **Recommended GPU:** NVIDIA Tesla T4 (or P100, 14.5+ GB VRAM) with PyTorch Automatic Mixed Precision (`use_amp=True`); optional `DataParallel` (`use_multi_gpu=True`) available for larger backbones.
- **Default Configuration:** `efficientnet_b0`, `256 x 256` input resolution, `batch_size=64`, `eval_batch_size=128`, `epochs=4`, `learning_rate=3e-4`, `num_workers=min(4, cpu_count)`, `prefetch_factor=2`, `header_scan_threads=64`, and `max_run_hours=10.5` (safe Kaggle 12h timeout guard).
- **High-Speed Data Pipeline:** Stat-free `os.scandir` indexing, `pydicom.config.IGNORE` validation skip, external metadata CSV fast-path (or 64-thread scan), and an optional 256-way sharded `uint8` cache (`enable_disk_cache=False` by default on full 753k runs to avoid Kaggle container `/tmp` OOM).
- **Live Kaggle Logging:** Timestamped, flushed `log_step()` updates report progress every `25,000` DICOM headers, every `500` training batches (with `img/s`, data vs. GPU ms, and ETA), and every `200` validation/test batches.
- **Memory & Disk Safety:** Slices are streamed lazily without loading the full dataset into RAM, and `/kaggle/working` stays clean (~20 GB quota respected while `/tmp` holds optional preprocessed cache).

---

## Notebook Execution Order

Execute cells sequentially from top to bottom across all 32 sections:

1. **Sections 1–5:** Project motivation, CT physics & mathematical formulation, Kaggle hardware inspection, dependency checks, and centralized `ProjectConfig` + deterministic seeding.
2. **Sections 6–9:** Automatic RSNA dataset discovery, exploratory data analysis, long-to-wide label restructuring (preserving float labels), and DICOM header/raw pixel exploration.
3. **Sections 10–12:** Calibrated Hounsfield Unit (HU) conversion via `pydicom` Modality LUT (handling `PixelPaddingValue` & `MONOCHROME1`), 3-window transformation, and 5-panel visual verification.
4. **Sections 13–17:** Cached DICOM path indexing, leakage-free **patient-level** `StratifiedGroupKFold` splitting (`PatientID` with `StudyInstanceUID` fallback), medically valid CT augmentations, PyTorch `Dataset`, and `DataLoader` verification.
5. **Sections 18–23:** Modular `HemorrhageClassifier` (`efficientnet_b0` default + `convnext_tiny`, `efficientnet_v2_s`, `resnet34`, `resnet50`) with portable `DataParallel` support, competition weighted BCEWithLogits loss (`[1, 1, 1, 1, 1, 2]`), evaluation metric, resumable AMP training engine with live batch logs and 10.5h time guard, training execution, and diagnostic curves.
6. **Sections 24–29:** Comprehensive multi-metric evaluation (Weighted Log Loss, ROC-AUC, PR-AUC, Brier Score, F1, Confusion Matrix), Grad-CAM interpretability, structured error analysis, TTA test inference, validated `submission.csv` generation, standalone `predict_dicom_slice()` export, and verified **ONNX** (`best_model.onnx`) export.
7. **Sections 30–32:** Kaggle optimization & troubleshooting guide, research discussion & limitations, and project summary.

---

## Model Architecture & CT Windowing Strategy

- **Backbone:** `efficientnet_b0` pretrained on ImageNet (`torchvision`), with a configurable registry supporting `convnext_tiny`, `efficientnet_v2_s`, `resnet34`, and `resnet50`, followed by `Dropout(0.2)` + `Linear(in_features, 6)` and independent element-wise sigmoid outputs.
- **3-Channel CT Windowing Input:**
  - **Channel 1 (Brain):** `WL = 40 HU`, `WW = 80 HU` (range `[0, 80]`) — parenchymal & intraventricular blood.
  - **Channel 2 (Subdural):** `WL = 80 HU`, `WW = 200 HU` (range `[-20, 180]`) — subtle extra-axial subdural/epidural bleeds.
  - **Channel 3 (Bone):** `WL = 600 HU`, `WW = 2800 HU` (range `[-800, 2000]`) — skull calvarium, fractures, and calcifications.

---

## Training Outputs

All outputs are saved under `/kaggle/working/rsna_ich_outputs/` (or `./rsna_ich_outputs/` locally):

- `checkpoints/best_model.pt` — Self-contained checkpoint (weights + architecture + CT windowing + label order + normalization metadata).
- `checkpoints/last_checkpoint.pt` — Full resumable training state (model, optimizer, scheduler, scaler, epoch, history).
- `artifacts/best_model.onnx` (and `/kaggle/working/best_model.onnx`) — Dynamic-batch ONNX probability model with embedded metadata and ONNX Runtime parity check.
- `artifacts/training_history.csv` — Per-epoch training loss, validation weighted log loss, ROC-AUC, PR-AUC, LR, runtime, and peak GPU memory.
- `artifacts/config.json`, `label_mapping.json`, `preprocessing_config.json`, `dataset_paths.json` — Complete reproducibility metadata.
- `artifacts/val_predictions.csv`, `evaluation_metrics.json`, `per_class_metrics.csv` — Validation predictions and evaluation metrics.
- `indices/` — Cached DICOM indices, patient metadata cache, and `train_split.csv` / `val_split.csv`.
- `submission.csv` — Validated competition submission (generated when test DICOMs and `sample_submission.csv` are available and `smoke_test=False`).

---

## Exported Models & Kaggle Benchmark Results

Trained weights, metrics, and evaluation plots are stored in [`models/`](./models) and [`results/`](./results):

- [`models/best_model.pt`](./models/best_model.pt) (16.4 MB) — Self-contained PyTorch checkpoint (EfficientNet-B0 weights + preprocessing & label config).
- [`models/best_model.onnx`](./models/best_model.onnx) (16.1 MB) — Dynamic-batch ONNX probability model (`opset=17`).
- [`results/evaluation_metrics.json`](./results/evaluation_metrics.json), [`results/per_class_metrics.csv`](./results/per_class_metrics.csv), [`results/training_history.csv`](./results/training_history.csv), and 9 diagnostic plots in [`results/plots/`](./results/plots).

### Validation Performance (107,504 Unseen-Patient CT Slices, Epoch 2 Checkpoint)

- **Overall Weighted Multi-Label Log Loss:** `0.07825` | **Mean ROC-AUC:** `0.9710` | **Mean PR-AUC:** `0.7238` | **Mean Brier:** `0.01891`

| Label | Support (+) | Prevalence (%) | Log Loss | ROC-AUC | PR-AUC | Brier | F1@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `epidural` | 449 | 0.418% | 0.01842 | 0.9531 | 0.1877 | 0.00412 | 0.1869 |
| `intraparenchymal` | 4,940 | 4.595% | 0.05312 | 0.9846 | 0.8594 | 0.01414 | 0.7919 |
| `intraventricular` | 3,726 | 3.466% | 0.03568 | 0.9911 | 0.8899 | 0.00963 | 0.8173 |
| `subarachnoid` | 5,220 | 4.856% | 0.08515 | 0.9597 | 0.7271 | 0.02295 | 0.6366 |
| `subdural` | 6,852 | 6.374% | 0.09986 | 0.9641 | 0.7703 | 0.02743 | 0.6643 |
| `any` *(weight=2)* | 15,278 | 14.212% | 0.12776 | 0.9734 | 0.9083 | 0.03519 | 0.8333 |

---

## Known Limitations & Attribution

- **Clinical Limitation:** This model is an educational and research prototype. It has not undergone clinical validation, regulatory approval, or prospective evaluation. Its predictions must not be used for diagnosis, treatment, or clinical decision-making.
- **Single-Slice 2D Context:** Evaluating axial slices independently cannot leverage 3D inter-slice continuity (which 2.5D, 3D CNN, or CNN-sequence architectures address).
- **Dataset Attribution:** Flanders AF, et al. The RSNA Brain CT Hemorrhage Dataset. *Radiology: Artificial Intelligence*. 2020;2(3). DOI: `10.1148/ryai.2020190211`. Respects non-commercial dataset terms; original DICOM files are not redistributed.
