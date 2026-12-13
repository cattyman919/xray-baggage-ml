## 1. Faster R-CNN Model

This model is a Faster R-CNN with a ResNet-50 FPN backbone for object detection, implemented using PyTorch/Torchvision.

**(Model Training)**

- **Base Model:**
  - `torchvision.models.detection.fasterrcnn_resnet50_fpn`
  - `weights`: `FasterRCNN_ResNet50_FPN_Weights.DEFAULT` (pre-trained on COCO)
- **Number of Classes (for detector head):**
  - `num_actual_classes`: 5
  - `num_classes_for_model`: 6 (actual classes + 1 for background)
- **Device:**
  - `cuda` if available, else `cpu`.
- **Batch Sizes:**
  - `batch_size_train`: 2
  - `batch_size_eval`: 1 (for validation and test loaders)
- **Number of Epochs:**
  - `num_epochs`: 2
- **Optimizer:**
  - `torch.optim.SGD`
  - `lr`: 0.002
  - `momentum`: 0.9
  - `weight_decay`: 0.0005
- **Learning Rate Scheduler:**
  - `torch.optim.lr_scheduler.StepLR`
  - `step_size`: 2 epochs
  - `gamma`: 0.1
- **Data Handling:**
  - Custom `XRayDataset` class used (parses YOLO annotations to Pascal VOC format).
  - `collate_fn` for batching.
- **Callbacks (Equivalent):**
  - No explicit `EarlyStopping`. Training runs for the fixed `num_epochs`.
  - Model Checkpoint: `torch.save(model.state_dict(), "fasterrcnn_xray_baggage.pth")` after training.
- **Validation:** Validation loss is calculated after each training epoch using the validation loader.

---

## 2. YOLOv8 Large Model

This model is YOLOv8 Large (`yolov8l.pt`) for object detection, implemented using the `ultralytics` library.

**(YOLOv8 Training, Evaluation, Prediction)**

- **Model Variant (Pre-trained):**
  - `model_variant`: 'yolov8l.pt' (YOLOv8 Large)
- **Dataset Configuration File:**
  - `data_yaml_path`: Path to `data.yaml` (e.g., `/kaggle/input/x-ray-baggage-anomaly-detection/data.yaml`)
- **Number of Epochs:**
  - `num_epochs`: 15
- **Image Size:**
  - `img_size`: 640x640 pixels
- **Batch Size:**
  - `batch_size`: 8 (Noted as critical for T4 GPU and may need reduction if OOM errors occur)
- **Device:**
  - `cuda` if available, else `cpu`.
- **Project & Experiment Naming:**
  - `project_name`: 'yolo_xray_detection_large'
  - `experiment_name`: 'run_l_model'
- **Optimizer:**
  - `optimizer`: 'auto' (YOLO determines the best, output log shows `AdamW(lr=0.001111, momentum=0.9)`)
  - `lr0`: 0.01 (default, but overridden by 'auto')
  - `lrf`: 0.01 (default)
  - `momentum`: 0.937 (default, but overridden by 'auto')
  - `weight_decay`: 0.0005
- **Learning Rate Scheduler & Warmup (Handled by YOLO trainer):**
  - `cos_lr`: False (default, implies a different scheduler, often step-based or similar for initial epochs, potentially with cosine annealing later if epochs were much higher)
  - `warmup_epochs`: 3.0
  - `warmup_momentum`: 0.8
  - `warmup_bias_lr`: 0.1
- **Data Augmentation (Default YOLO augmentations):**
  - `augment`: False (explicitly set, meaning standard YOLOv8 augmentations are applied unless further customized)
  - The log shows: `albumentations: Blur(p=0.01), MedianBlur(p=0.01), ToGray(p=0.01), CLAHE(p=0.01)`
  - `mosaic`: 1.0 (for the initial part of training, usually turned off for last few epochs - `close_mosaic=10`)
  - `mixup`: 0.0
  - `copy_paste`: 0.0
  - Other geometric augmentations like `degrees`, `translate`, `scale`, `shear`, `perspective`, `flipud`, `fliplr` have default values.
- **Callbacks (Built-in to YOLO trainer):**
  - `EarlyStopping`: `patience=100` (default used in this run)
  - `ModelCheckpoint`: Implicitly saves `best.pt` and `last.pt` in the `project_name/experiment_name/weights/` directory.
  - `save_period`: -1 (default, saves checkpoints at end and best)
- **Loss Components (YOLOv8 specific):**
  - `box`: Box loss coefficient (default 7.5)
  - `cls`: Classification loss coefficient (default 0.5)
  - `dfl`: Distribution Focal Loss coefficient (default 1.5)
- **Validation:** Performed automatically on the 'val' split (defined in `data.yaml`) at the end of each epoch.
