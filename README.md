# InstColorization 2025 (Inference-only)

Modern, portable image colorization using the SIGGRAPH17 and ECCV16 models. This branch focuses on clean inference and ONNX export with automatic weight download.

## Installation
```bash
pip install -r requirements.txt
```
PyTorch will auto-select CPU/GPU/DirectML based on your environment.

## Usage
Colorize a single image or a folder:
```bash
python colorize.py path/to/image_or_folder --style siggraph17 --output results
python colorize.py path/to/image_or_folder --style eccv16 --output results
```
- Styles: `siggraph17` (larger) or `eccv16` (smaller).
- Weights auto-download to `checkpoints/base/` (global cache is used if already present).
- Devices: auto-detected, or specify `--device cpu|cuda|directml`.

## ONNX Export
```bash
python export_onnx.py --style siggraph17 --output checkpoints/base/siggraph.onnx --dynamic --validate
python export_onnx.py --style eccv16 --output checkpoints/base/eccv16.onnx --validate
```
- Uses opset 17, optional dynamic spatial axes, and validates with onnxruntime (CPU/DirectML when available).

## Branches
- `implementation` — clean, modern inference-only version (this branch).
- `legacy-full-original-with-training-data` — full legacy project with training and fusion pipelines.

Maintained by Cyberbonk.
