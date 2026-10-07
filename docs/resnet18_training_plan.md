# ResNet18 implementation and first training run

Goal: preserve reproducible conversion/training code and train the approved six-class baseline on the completed instance-disjoint dataset.

User approved implementation and local training on 2026-10-07 after reviewing the architecture and file layout. Continue in the existing feature worktree; preserve old data and outputs.

## Design and contracts

- Class order: mug, bottle, can, bowl, camera, laptop. Train/val/test = 4320/720/2160 images from 36/12/12 instances.
- RGB full-frame resize 224, ImageNet normalization, no random crops or synthetic OOD augmentation. Save prepared uint8 CHW arrays and labels with provenance; normalize to float32 when loading.
- `vision.preprocessing.preprocess_rgb(rgb, image_size=224)` returns normalized float32 CHW tensor; `resize_rgb` returns resized uint8 HWC; `normalize_chw` normalizes uint8 CHW.
- `vision.dataset.prepare_dataset(source_root, output_dir, image_size=224)` validates index/class/split/content hashes, writes separate split caches and receipt; safe same-recipe reuse only.
- `PreparedImageDataset(prepared_dir, split)` exposes `.rows` and returns `(tensor, int_label, int_index)`; class order remains explicit and test is never used for training/model selection.
- `vision.model.ResNet18Classifier(pretrained=True)` returns logits via `forward`, `(logits, embedding)` via `forward_with_embedding`; `set_training_stage('head'|'finetune')` freezes backbone or enables layer3/layer4/fc, keeping all BatchNorm frozen including statistics.
- `ResNet18Recognizer(checkpoint_path, device='cpu', calibration_path=None)` implements existing `predict(RGB)` contract, retaining legacy fixture classes.
- AdamW, batch64, weight decay1e-4. Head5epochs lr1e-3; fine-tune up to25epochs backbone1e-5/head1e-4, cosine decay, validation NLL checkpoint, patience7. Seed42. Frozen BN, default AMP on CUDA. Raw logits to cross entropy.
- Checkpoint includes model, optimizer/scheduler/scaler and RNG state, completed epoch, best loss, early-stop state, config, class names, input size, preparation fingerprint. Resume verifies recipe and source compatibility.
- Training progress/status, epoch metrics, best/last weights, validation predictions, per-class/view/instance metrics, confusion matrix, curves and failures live outside Git. Temperature calibration uses validation only. Test scores are reserved.

## Work items and verification

- [x] Data/preprocessing: write failing tests for RGB channel values, full-frame retention, frozen labels, split leakage, corrupt input and cache provenance; implement and run focused tests. CLI saves prepared data and representative input preview.
- [x] Model/inference: test six logits/512 embedding, frozen-BN behavior, stage gradient boundaries, and checkpoint inference round-trip; implement using pretrained torchvision ResNet18, preserve fixture interfaces.
- [x] Training/reporting: test metric calculations, finite temperature fitting, checkpoint/recipe rejection and resume progression; implement reusable trainer and thin CLI. Run small controlled smoke training before full data.
- [x] Environment: use separate GPU runtime, verify actual CUDA forward/backward, retain environment versions and launchers. Never change Isaac installation.
- [x] Actual run: prepare 7200 images, inspect resized class previews, train with4320, select/calibrate with720, record actual epochs/time/results. Keep test2160 out of training and development metrics.
- [x] Verify: full CPU test suite, independent code review, training exit/state/counts, reload best weights and compare saved validation results. Save factual report and runnable instructions.

## Review focus

1. Do not silently swap RGB/BGR or infer alphabetical class indices.
2. Reject instances crossing splits and file/path/hash corruption before model fitting.
3. A model.train() call must not update frozen BatchNorm statistics.
4. Resume must restore optimization/RNG/progress and reject mismatched data/config.
5. Validation reuse is development evidence; final testing stays held out, and confidence calibration is not a correctness guarantee.
