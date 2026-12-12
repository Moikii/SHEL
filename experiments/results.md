| Training data | Own test set mAP50-95 | Realistic test set mAP50-95 | Precision | Recall | Real photos correct |
|---|---:|---:|---:|---:|---:|
| all variations | 0.978 | **0.973** | 0.975 | 0.962 | 36/36 |
| without overlap | 0.998 | **0.872** | 0.960 | 0.882 | 36/36 |
| without rotation | 0.992 | **0.159** | 0.438 | 0.168 | 36/36 |
| without lighting | 0.980 | **0.813** | 0.815 | 0.750 | 36/36 |
| without camera effects | 0.980 | **0.916** | 0.920 | 0.855 | 34/36 |
| no variation at all | 1.000 | **0.071** | 0.150 | 0.154 | 34/36 |
| all variations, 2,500 images | 0.935 | **0.940** | 0.942 | 0.903 | 36/36 |
| all variations, 40,000 images | 0.985 | **0.985** | 0.988 | 0.975 | 36/36 |

| Training settings (all variations, 10,000 images unless noted) | Training time | Realistic test set mAP50-95 | Precision | Recall | Real photos correct |
|---|---:|---:|---:|---:|---:|
| YOLOv8n, 20 epochs, 640 px (reference) | 5 min | **0.973** | 0.975 | 0.962 | 36/36 |
| 10 epochs | 3 min | **0.961** | 0.972 | 0.932 | 36/36 |
| 40 epochs | 10 min | **0.980** | 0.981 | 0.971 | 36/36 |
| YOLO11n instead of YOLOv8n | 5 min | **0.974** | 0.979 | 0.954 | 36/36 |
| 416 px input instead of 640 | 3 min | **0.959** | 0.964 | 0.946 | 35/36 |
| 40,000 images, 640 px | 20 min | **0.985** | 0.988 | 0.975 | 36/36 |
| 40,000 images, 416 px input (used on the website) | 12 min | **0.977** | 0.973 | 0.975 | 36/36 |
