"""Render each unique action-context frame with the union of retained joints.

Overlapping and simultaneous action windows can retain different joints after
temporal filtering. The union shows every point used by at least one window,
without silently treating duplicated windows as additional reviewed frames.
"""

import argparse
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image, ImageDraw

from prepare_round2_refinement import EDGES, read, round_paths, save, sha


def render(round_number, fight):
    pose, rgb, destination, source_path = round_paths(round_number, fight)
    inventory_path = destination / 'overlay_inventory.json'
    if inventory_path.is_file():
        inventory = read(inventory_path)
    else:
        # Regenerate the compact inventory after cleanup. Never claim a new
        # visual review: the identity decisions and masks remain authoritative.
        source = read(source_path)
        audit = read(destination / 'identity_decisions.json')
        assert sha(source_path) == audit['annotations_sha256']
        assert sha(pose / 'pose.jsonl') == audit['pose_sha256']
        assert sha(pose / 'tracking.jsonl') == audit['tracking_sha256']
        margin = round(float(source['fps']) * .8 / 2)
        inventory = {
            'source_revision': source['revision'], 'annotations_sha256': sha(source_path),
            'pose_sha256': audit['pose_sha256'], 'tracking_sha256': audit['tracking_sha256'],
            'fps': source['fps'], 'frame_count': source['frame_count'],
            'fighter_counts': {fighter: {} for fighter in sorted({a['fighter'] for a in source['actions']})},
            'actions': [
                {**{key: a[key] for key in ('action_id', 'label', 'fighter', 'start_frame', 'end_frame')},
                 'review_window': [max(0, a['start_frame'] - margin),
                                   min(source['frame_count'] - 1, a['end_frame'] + margin)]}
                for a in source['actions']
            ],
        }
        save(inventory_path, inventory)
    report = read(destination / 'geometry_report.json')
    identity_path = destination / 'identity_decisions.json'
    mask_path = destination / 'geometry_masks.npz'
    assert report['identity_audit_complete']
    assert report['identity_decisions_sha256'] == sha(identity_path)
    identities = {row['frame_index']: row['fighters'] for row in read(identity_path)['frames']}
    manifest = read(rgb / 'manifest.json')
    annotation = read(source_path)
    assert sha(source_path) == inventory['annotations_sha256']
    assert sha(rgb / 'manifest.json') == annotation['source_sha256']
    assert (manifest['decoded_frames'], manifest['fps']) == (annotation['frame_count'], annotation['fps'])
    capture = cv2.VideoCapture(manifest['video'])
    assert capture.isOpened(), manifest['video']
    width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    assert width > 0 and height > 0
    names = report['joint_names']
    edges = [(names.index(a), names.index(b)) for a, b in EDGES]
    fighters = sorted(inventory['fighter_counts'])
    assert len(fighters) == 2
    records = defaultdict(dict)
    with np.load(mask_path) as archive:
        assert archive['action_ids'].tolist() == [a['action_id'] for a in inventory['actions']]
        frame_indices = archive['frame_indices']
        point_masks = archive['point_mask']
        coordinates = archive['coordinates_px']
        for index, action in enumerate(inventory['actions']):
            order = (action['fighter'], next(name for name in fighters if name != action['fighter']))
            for offset, frame in enumerate(frame_indices[index]):
                frame = int(frame)
                if frame < 0:
                    continue
                for slot, fighter in enumerate(order):
                    mask = point_masks[index, offset, slot]
                    xy = coordinates[index, offset, slot]
                    record = records[frame].setdefault(fighter, {
                        'mask': np.zeros(len(names), bool), 'xy': np.zeros((len(names), 2), np.float32),
                    })
                    overlap = record['mask'] & mask
                    assert np.allclose(record['xy'][overlap], xy[overlap], atol=1e-4)
                    record['xy'][mask] = xy[mask]
                    record['mask'] |= mask
    assert set(records) == set(identities)
    output = destination / 'joint_review_overlays' / sha(mask_path)
    output.mkdir(parents=True, exist_ok=True)
    sheet_indices = sorted({frame // 16 for frame in records})
    sheets = []
    colors = ('#52ff70', '#42b5ff')
    for sheet_index in sheet_indices:
        sheet = manifest['sheets'][sheet_index]
        sheet_path = rgb / sheet['file']
        if sheet_path.is_file():
            with Image.open(sheet_path) as source:
                original = source.convert('RGB')
        else:
            # Rebuild just this visual sheet from the original video when its
            # disposable RGB contact sheet was removed by round cleanup.
            assert capture.set(cv2.CAP_PROP_POS_FRAMES, sheet['start_frame'])
            original = Image.new('RGB', (4 * 480, 4 * 270))
            for frame in range(sheet['start_frame'], sheet['end_frame'] + 1):
                ok, bgr = capture.read()
                assert ok, f'Cannot decode frame {frame}'
                bgr = cv2.resize(bgr, (480, 270))
                cv2.rectangle(bgr, (0, 0), (205, 27), (0, 0, 0), -1)
                cv2.putText(bgr, f"f{frame}  {frame / manifest['fps']:.2f}s", (5, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, .62, (0, 255, 255), 1, cv2.LINE_AA)
                tile = frame - sheet['start_frame']
                original.paste(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)),
                               (tile % 4 * 480, tile // 4 * 270))
        tw, th = original.width // 4, original.height // 4
        stride = th + 30
        result = Image.new('RGB', (original.width, 4 * stride))
        reviewed_frames = []
        for frame in range(sheet['start_frame'], sheet['end_frame'] + 1):
            if frame not in records:
                continue
            reviewed_frames.append(frame)
            tile = frame - sheet['start_frame']
            x, y = tile % 4 * tw, tile // 4 * th
            crop = original.crop((x, y, x + tw, y + th))
            draw = ImageDraw.Draw(crop)
            for fighter, color in zip(fighters, colors, strict=True):
                pose = records[frame][fighter]
                xy = pose['xy'] * (tw / width, th / height)
                mask = pose['mask']
                for a, b in edges:
                    if mask[a] and mask[b]:
                        draw.line([tuple(xy[a]), tuple(xy[b])], fill=color, width=2)
                for px, py in xy[mask]:
                    draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=color)
            result_y = tile // 4 * stride
            result.paste(crop, (x, result_y))
            legend = ImageDraw.Draw(result)
            for slot, (fighter, color) in enumerate(zip(fighters, colors, strict=True)):
                choice = identities[frame][fighter]['status']
                count = int(records[frame][fighter]['mask'].sum())
                legend.text((x + 3, result_y + th + slot * 15),
                            f'{fighter}: {choice} | {count}/17', fill=color)
        filename = sheet['file']
        result.save(output / filename, quality=90)
        sheets.append({'file': filename, 'frames': reviewed_frames})
    save(output / 'manifest.json', {
        'source_revision': inventory['source_revision'],
        'annotations_sha256': inventory['annotations_sha256'],
        'identity_decisions_sha256': sha(identity_path),
        'base_masks_sha256': sha(mask_path),
        'scope': 'Union of retained joints across overlapping action windows; no visual approval is implied.',
        'fighters_and_colors': dict(zip(fighters, colors, strict=True)),
        'frame_count': len(records), 'sheets': sheets,
    })
    capture.release()
    print(f'{len(records)} unique frames, {len(sheets)} sheets: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round', type=int, choices=range(1, 6))
    parser.add_argument('--fight', choices=('i', 'ii', 'bh', 'bf', 'bf2', 'by', 'cd', 'ci', 'hr', 'fd', 'th', 'db2', 'sj', 'jk', 'ns2'), required=True)
    args = parser.parse_args()
    render(args.round, args.fight)
