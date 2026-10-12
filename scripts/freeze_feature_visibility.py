"""Freeze manually reviewed RGB visibility labels; never infer labels from view IDs."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIEWS = ['FRONT', 'LEFT', 'RIGHT', 'TOP', 'BACK', 'CLOSER']


def freeze(annotation_dir, destination):
    annotation_dir, destination = Path(annotation_dir), Path(destination)
    manifest = json.loads((annotation_dir / 'manifest.json').read_text(encoding='utf-8'))
    reviews = []
    for name in ('labels_mug_camera.json', 'labels_bottle_can.json', 'labels_bowl_laptop.json'):
        reviews.extend(json.loads((annotation_dir / name).read_text(encoding='utf-8')))
    by_id = {r['group_id']: r for r in reviews}
    if len(reviews) != 84 or len(by_id) != 84 or set(by_id) != {g['group_id'] for g in manifest['groups']}:
        raise ValueError('Require one visual review for each of the 84 selected groups')
    records = []
    for group in manifest['groups']:
        review = by_id[group['group_id']]
        values = review['visible']
        if len(values) != 6 or any(type(v) is not int or v not in (0, 1) for v in values):
            raise ValueError('Require six manually reviewed binary labels')
        for image, view in zip(group['images'], VIEWS):
            if image['view_id'] != view or hashlib.sha256(Path(image['path']).read_bytes()).hexdigest() != image['sha256']:
                raise ValueError('Source image identity changed')
        records.append({**group, **review,
                        'source_image_sha256': [i['sha256'] for i in group['images']]})
    result = dict(schema_version=1, bank_fingerprint=manifest['bank_fingerprint'],
                  view_ids=VIEWS, targets=manifest['targets'], criterion=manifest['criterion'],
                  scope='all 60 independent instances; start_index=0; 504 candidate RGB images',
                  limitation='Assistant visual annotations, not independent human inter-rater validation; single start per model.',
                  group_count=84, image_count=504, records=records)
    text = json.dumps(result, indent=2, ensure_ascii=False) + '\n'
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.read_text(encoding='utf-8') != text:
        raise ValueError('Refuse to overwrite an existing different frozen annotation')
    destination.write_text(text, encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotation-dir', type=Path, default=Path('D:/robot_rl/YCB_Camera_Demo/outputs/feature_visibility_annotations_20261012'))
    parser.add_argument('--destination', type=Path, default=ROOT / 'data/feature_visibility_pilot.json')
    args = parser.parse_args()
    result = freeze(args.annotation_dir, args.destination)
    print(json.dumps({'groups': result['group_count'], 'images': result['image_count']}))
