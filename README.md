# MT-NET

**Multiscale Texture-Aware Defect Detection in Tire X-Ray Images**

MT-NET is a YOLO26n-based detector for internal tire defects in X-ray images. It uses ADown for backbone downsampling, a Multi-Scale Multi-Kernel Focus Fusion (MSMKF) neck for cross-scale feature fusion, and a Texture-Enhanced Calibration (TEC) head for Haar-based classification calibration and learnable regression feature scaling.

## Repository layout

| Path | Contents |
| --- | --- |
| `ultralytics/` | Modified Ultralytics package used by the experiment scripts. |
| `ultralytics/cfg/models/` | Eight configurations covering YOLO26n and all combinations of ADown, MSMKF, and TEC. |
| `train.py`, `val.py` | Training and test evaluation entry points for tire X-ray detection. |
| `MT_YOLO/` | Magnetic tile mask conversion, split manifest, dataset configuration, and training script. |
| `Degenerate/` | Test image corruption and robustness evaluation scripts. |
| `evaluate_morphology_recall.py` | Recall by the aspect ratio and class of each ground-truth box. |

The YAMLs refer to MSMKF as `FocusFeature` and to the TEC head as `Detect_TEC`. Both are registered in the bundled `ultralytics/` package.

## Environment

The author-reported experimental platform uses Windows 11 Pro (25H2), an Intel Core i5-13600KF CPU, an NVIDIA GeForce RTX 4080 GPU (16 GB), and 64 GB of system memory. The following software versions were checked in the author's training environment.

| Component | Version |
| --- | --- |
| Python | 3.11.15 |
| PyTorch | 2.1.0+cu121 |
| torchvision | 0.16.0+cu121 |
| CUDA used by the PyTorch build | 12.1 |
| cuDNN | 8.8.1 |
| Modified Ultralytics package | 8.4.11 20260901 |

Run commands from the repository root so Python can import the bundled modified `ultralytics/` package. Install the project dependencies in a Python 3.11 environment with the following command.

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` lists pinned dependencies selected from the author-reported environment for detection, MT data preparation, degradation evaluation, morphology recall, and the standalone ADown FLOP demonstration. `requirements_environment.txt` preserves the complete package list supplied by the author.

The reported environment contains NumPy 1.26.4 and OpenCV 5.0.0.93. OpenCV 5.0.0.93 declares NumPy >=2 on Python 3.11, so these two recorded versions conflict under pip's dependency resolver. The installation file uses OpenCV 4.11.0.86, which supports NumPy 1.26.4. The original versions remain recorded in `requirements_environment.txt`. This OpenCV adjustment is for fresh installation and has not been validated by repeating the paper's experiments. Fresh-environment installation and full training with this dependency file are pending.

The cleaned package also passed model construction and synthetic forward/backward checks in a separate environment with PyTorch 2.8.0+cu126 and torchvision 0.23.0+cu126. Full training was not repeated during those checks.

Confirm that Python resolves `ultralytics` to this repository before running training or evaluation:

```bash
python -c "import ultralytics; print(ultralytics.__file__)"
```

## Datasets

### Tire X-ray defects

Download the public [Tire X-ray defect dataset](https://doi.org/10.5281/zenodo.11381120). Use YOLO-format images and labels in paired `images/<split>/` and `labels/<split>/` directories. Set the local dataset root and the train, validation, and test entries in your dataset YAML. The class order is `2#-open`, `cords_defects`, `impurity`, and `belt_cuobian`. The exact file lists for the paper's tire splits are pending.

### Magnetic tile surface defects

Download the [Magnetic Tile Defect Dataset](https://github.com/abin24/Magnetic-tile-defect-datasets.) and extract the original images and masks. To generate the YOLO detection dataset in a new output directory, run:

```bash
python -m pip install -r MT_YOLO/requirements_prepare.txt
python -m MT_YOLO.prepare_mt --source path/to/extracted-mt --output datasets/mt --seed 2026
```

The preparation script converts mask components to bounding boxes. The reference split in `MT_YOLO/split_manifest.csv` contains 802 training, 266 validation, and 270 test images. The five target classes are Blowhole, Break, Crack, Fray, and Uneven. Defect-free images use empty label files.

## Training and evaluation

For the tire dataset, set `yaml_path` and `data` in `train.py` to the architecture YAML and your tire dataset YAML. Use `ultralytics/cfg/models/yolo26.yaml` for the baseline or `ultralytics/cfg/models/yolo26-ADown-MSMKF-TEC.yaml` for MT-NET. Choose the corresponding YAML for each ablation. The saved baseline and MT-NET training logs used a 640-pixel input, batch size 4, up to 300 epochs, MuSGD, and an initial learning rate of 0.010.

```bash
python train.py
```

For magnetic tile training, use the prepared dataset path. The script creates a local `data_runtime.yaml` for the specified data directory.

```bash
python -m MT_YOLO.train_mt --model ultralytics/cfg/models/yolo26.yaml --data-dir datasets/mt --name MT_YOLO26n
python -m MT_YOLO.train_mt --model ultralytics/cfg/models/yolo26-ADown-MSMKF-TEC.yaml --data-dir datasets/mt --name MT_NET
```

Set `model_path` in `val.py` to the trained checkpoint and `data` to the corresponding dataset YAML. Set the test split in that YAML before running the evaluation:

```bash
python val.py
```

## Additional tire experiments

**Image degradation.** In `Degenerate/generate_robust_dataset.py`, set `DATA_YAML` and `OUT_ROOT`. In `Degenerate/evaluate_robustness.py`, set `ROBUST_ROOT` to the same output directory and configure `RESULT_ROOT` and `MODELS`. The conditions are clean, Gaussian noise (σ = 10, 20, 30), Gaussian blur (3 × 3 and 7 × 7), and reduced contrast (0.8 and 0.6).

```bash
python -m Degenerate.generate_robust_dataset
python -m Degenerate.evaluate_robustness
```

**Morphology recall.** In `evaluate_morphology_recall.py`, set `root` to the tire dataset directory and `weights` to the YOLO26n and MT-NET checkpoints. The script groups ground-truth boxes by their long-side-to-short-side ratio (elongated ≥ 3, compact < 3). It uses a confidence threshold of 0.25 and matches predictions to ground-truth boxes of the same class at IoU ≥ 0.50.

```bash
python evaluate_morphology_recall.py
```

## Reported tire X-ray results

| Model | mAP@0.5 (%) | mAP@0.5:0.95 (%) | Parameters (M) |
| --- | ---: | ---: | ---: |
| YOLO26n | 91.37 | 55.44 | 2.38 |
| MT-NET | 93.50 | 57.86 | 2.27 |

## Acknowledgements

The detector implementation is based on [Ultralytics](https://github.com/ultralytics/ultralytics). ADown is adopted from [YOLOv9](https://github.com/WongKinYiu/yolov9).
