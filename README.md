# AI-Based Detection of Environmental Pollution Using Computer Vision

Code and results for the master's thesis of **Selçuk Görsay**, Department of Artificial Intelligence, Near East University (2026). Supervisor: Prof. Dr. Gülsüm Aşıksoy.

The thesis tests whether YOLO object detectors can find litter in photographs of natural landscapes reliably enough to support environmental monitoring and the community clean-up initiative **CyNoLitter** in Cyprus.

## Main results

| Experiment | Result |
|---|---|
| E1: augmentation ablation (YOLOv8m, TACO, 7 classes) | Full augmentation +6.9 pp mAP@50 over none (12.5% → 19.4%, p = .003) |
| E2: architectures (7 classes) | YOLOv8m 19.3%, YOLO11m 18.8%, YOLO26m 21.8% mAP@50 |
| E3: task | 1 class 51.2% vs 7 classes 19.3% mAP@50 (YOLOv8m) |
| E4: cross-dataset (YOLO26m, 1 class) | Trained on TACO + PlastOPol + BePLi: 62.3 / 85.5 / 53.1% mAP@50 on the three test sets |
| E5: robustness | Small objects are the main weakness; lighting has little effect |
| E6: CyNoLitter Cyprus photos (32 images, 675 items) | AP@50 71.2% against model-assisted labels; 74.8% with a person filter; count correlation ρ = .83 |
| E6: blind re-labelling (9 photos) | AP@50 43.1% against independent labels (73.9% against model-assisted labels on the same photos): model-assisted labels inflate the score |

All numbers are on held-out test images. E1–E3 are means over three seeds.

## Repository contents

```
notebooks/   Kaggle notebooks, in the order they were run
results/     result tables (CSV) behind every table in Chapter IV
figures/     figures used in the thesis
prototype/   web app: upload a photo, see litter boxes and the count
```

| Notebook | What it does |
|---|---|
| `01_taco_prep_and_baseline` | Converts TACO to YOLO format (7 classes and 1 class), stratified 70/20/10 split (seed 42), E0 zero-shot baseline |
| `02_augmentation_ablation` | E1: five augmentation configurations × three seeds |
| `03_architectures_and_tasks` | E2 and E3: YOLOv8m / YOLO11m / YOLO26m, 1 class vs 7 classes |
| `04_cross_dataset` | E4: YOLO26m on every combination of TACO, PlastOPol and BePLi |
| `05_robustness_and_cyprus` | E5: robustness by object size, lighting and background; pre-labels for the Cyprus photos |
| `06_cyprus_evaluation` | E6: evaluation on the corrected Cyprus labels, person filter, counting accuracy, and comparison with the blind re-labelling of nine photos |

## How to run

The notebooks were written for **Kaggle Notebooks** (NVIDIA Tesla T4 GPU, internet on). Each notebook lists its required inputs in its first cell. Training settings: 640 px input, batch 16, AdamW (lr0 = 0.000909), Ultralytics 8.3 (notebooks 01–02) and 8.4.183 (03–06).

## Prototype

`prototype/app.py` is a small web app (Gradio). Upload a photo and it shows the detected litter, the number of items and a litter level (clean / light / moderate / heavy). A person filter removes boxes on people, as in E6.

```
cd prototype
pip install -r requirements.txt   # Python 3.9+ (Gradio 4) or 3.10+ (Gradio 5)
# put the trained weights here as best.pt (Kaggle: 04-cross-dataset → Output → yolo26m_TPB/best.pt)
python app.py
```

## Data

| Dataset | Source | Licence |
|---|---|---|
| TACO | Proença & Simões (2020), http://tacodataset.org | CC BY 4.0 |
| PlastOPol | Córdova et al. (2022), Zenodo record 5829156 | CC BY 4.0 |
| BePLi v1 | Hidaka et al. (2023), SEANOE | CC BY-NC-SA 4.0 |
| CyNoLitter Cyprus test set | photographs from CyNoLitter clean-ups, northern Cyprus, 2025–2026 | **not published** |

The Cyprus photographs show identifiable volunteers, so the images, labels and per-image predictions are not included. Only aggregate results are published.

## Citation

Görsay, S. (2026). *AI-based detection of environmental pollution using computer vision* [Master's thesis, Near East University].

## Licence

Code: MIT (see `LICENSE`). Datasets keep their own licences.
