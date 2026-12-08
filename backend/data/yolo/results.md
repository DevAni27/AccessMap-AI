# Photo model results (2026-12-09 02:19)

YOLOv8 (`yolov8s.pt`, 640px) fine-tuned on the merged Roboflow Universe datasets (data/yolo/dataset_report.md). Scored once on the **test** split, which was never used for training or for choosing the epoch.

| Class | Boxes | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| **all** | 1764 | 0.80 | 0.70 | **0.78** | 0.54 |
| ramp | 99 | 0.76 | 0.69 | 0.75 | 0.52 |
| stairs | 617 | 0.83 | 0.69 | 0.78 | 0.51 |
| handrail | 233 | 0.59 | 0.75 | 0.74 | 0.60 |
| lift | 156 | 0.67 | 0.46 | 0.55 | 0.28 |
| escalator | 174 | 0.96 | 0.93 | 0.95 | 0.89 |
| wheelchair_symbol | 94 | 0.88 | 0.93 | 0.95 | 0.66 |
| accessible_parking_sign | 73 | 0.97 | 0.59 | 0.82 | 0.44 |
| door | 318 | 0.76 | 0.54 | 0.66 | 0.40 |

Curves, confusion matrix, sample predictions: `models/yolo_runs/accessibility/` and `models/yolo_runs/accessibility_test/`.
