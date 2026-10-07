"""Reload a checkpoint and report validation metrics; the test split stays held out."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    from torch.utils.data import DataLoader
    from vision.dataset import PreparedImageDataset
    from vision.inference import ResNet18Recognizer
    from vision.reporting import save_validation_report
    from vision.train import run_epoch, write_json, seed_everything
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-dir', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--calibration')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Choose an empty evaluation output directory')
    torch.set_num_threads(4)
    seed_everything(42)
    data = PreparedImageDataset(args.prepared_dir, 'val')
    recognizer = ResNet18Recognizer(args.checkpoint, args.device, args.calibration)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint.get('prepared_fingerprint') != data.fingerprint:
        raise ValueError('Checkpoint and prepared dataset fingerprint mismatch')
    if recognizer.image_size != data.manifest['image_size']:
        raise ValueError('Checkpoint and prepared image size mismatch')
    result = run_epoch(recognizer.model, DataLoader(data, batch_size=64, shuffle=False),
                       torch.device(args.device), return_predictions=True)
    metrics = save_validation_report(output, result['logits'], result['labels'], data.rows,
                                      data.manifest['class_names'], temperature=recognizer.temperature,
                                      source_root=data.manifest.get('source_root'))
    # Verify that reading original PNGs through predict() matches the cached path.
    import numpy as np
    from PIL import Image
    checked = []
    for index in range(0, len(data), max(1, len(data) // 6)):
        row = data.rows[index]
        with Image.open(Path(data.manifest['source_root']) / row['image']) as image:
            prediction = recognizer.predict(np.asarray(image).copy())
        expected = torch.softmax(result['logits'][index] / recognizer.temperature, dim=0).numpy()
        if not np.allclose(prediction.class_probabilities, expected, atol=2e-5, rtol=2e-4):
            raise AssertionError('PNG inference differs from prepared-cache inference')
        checked.append(row['image'])
    verification = dict(state='PASS', evaluated_split='val', images=len(data),
                         accuracy=metrics['accuracy'], macro_f1=metrics['macro_f1'],
                         nll=metrics['nll'], ece=metrics['ece'],
                         original_png_checks=checked, test_images_evaluated=0)
    write_json(output / 'reload_verification.json', verification)
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    main()
