"""Render all selected context frames at a larger scale for manual joint review.

Every point retained by any overlapping action window is shown. This script
creates visual evidence only; it never marks frames reviewed or accepts masks.
"""

import argparse
from collections import defaultdict

import cv2
import numpy as np

from prepare_round2_refinement import read, round_paths, sha


def main(round_number, fight, intervals):
    _, rgb, destination, _ = round_paths(round_number, fight)
    inventory = read(destination / 'overlay_inventory.json')
    report = read(destination / 'geometry_report.json')
    identity_path = destination / 'identity_decisions.json'
    assert report['identity_decisions_sha256'] == sha(identity_path)
    identities = {item['frame_index']: item['fighters'] for item in read(identity_path)['frames']}
    wanted = set()
    for interval in intervals:
        start, end = map(int, interval.split(':'))
        assert 0 <= start <= end
        wanted.update(range(start, end + 1))
    assert wanted <= set(identities), 'Some requested frames are outside the action contexts.'
    fighters = sorted(inventory['fighter_counts'])
    records = defaultdict(dict)
    mask_path = destination / 'geometry_masks.npz'
    with np.load(mask_path) as data:
        frame_indices = data['frame_indices']
        point_masks = data['point_mask']
        coordinates = data['coordinates_px']
        for action_index, action in enumerate(inventory['actions']):
            order = (action['fighter'], next(name for name in fighters if name != action['fighter']))
            for offset, value in enumerate(frame_indices[action_index]):
                frame = int(value)
                if frame not in wanted:
                    continue
                for slot, fighter in enumerate(order):
                    mask = point_masks[action_index, offset, slot]
                    xy = coordinates[action_index, offset, slot]
                    record = records[frame].setdefault(fighter, {
                        'mask': np.zeros(17, bool), 'xy': np.zeros((17, 2), np.float32),
                    })
                    overlap = record['mask'] & mask
                    assert np.allclose(record['xy'][overlap], xy[overlap], atol=1e-4)
                    record['xy'][mask] = xy[mask]
                    record['mask'] |= mask
    assert set(records) == wanted
    video = read(rgb / 'manifest.json')['video']
    cap = cv2.VideoCapture(video)
    assert cap.isOpened(), video
    out = destination / 'joint_details' / sha(mask_path)
    out.mkdir(parents=True, exist_ok=True)
    frames = sorted(wanted)
    for offset in range(0, len(frames), 4):
        group = frames[offset:offset + 4]
        panels = []
        for frame in group:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = cap.read()
            assert ok, f'Cannot read frame {frame}'
            height, width = image.shape[:2]
            points = [record['xy'][record['mask']] for record in records[frame].values()
                      if record['mask'].any()]
            if points:
                points = np.vstack(points)
                lo, hi = points.min(axis=0), points.max(axis=0)
                center = (lo + hi) / 2
                span = np.maximum((hi - lo) * 1.55, [350, 500])
                x0, y0 = np.maximum(center - span / 2, 0).astype(int)
                x1, y1 = np.minimum(center + span / 2, [width, height]).astype(int)
                if x1 - x0 < 50 or y1 - y0 < 50:
                    x0, y0, x1, y1 = 0, 0, width, height
            else:
                x0, y0, x1, y1 = 0, 0, width, height
            for fighter, color in zip(fighters, ((40, 255, 80), (255, 180, 40)), strict=True):
                record = records[frame][fighter]
                for joint, (px, py) in enumerate(record['xy']):
                    if record['mask'][joint]:
                        pos = (int(px), int(py))
                        cv2.circle(image, pos, 6, color, -1)
                        cv2.putText(image, str(joint), (pos[0] + 6, pos[1] - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
            crop = image[y0:y1, x0:x1]
            scale = min(850 / crop.shape[1], 700 / crop.shape[0])
            resized = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)))
            panel = np.zeros((750, 850, 3), dtype=np.uint8)
            panel[:resized.shape[0], :resized.shape[1]] = resized
            cv2.putText(panel, f'frame {frame}', (8, 722), 0, .7, (255, 255, 255), 1)
            for row, (fighter, color) in enumerate(zip(fighters, ((40, 255, 80), (255, 180, 40)), strict=True)):
                cv2.putText(panel, f'{fighter}: {identities[frame][fighter]["status"]}',
                            (220 + row * 300, 722), 0, .45, color, 1)
            panels.append(panel)
        while len(panels) < 4:
            panels.append(np.zeros_like(panels[0]))
        path = out / ('frames_' + '_'.join(map(str, group)) + '.jpg')
        assert cv2.imwrite(str(path), np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:]))),
                           [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(path)
    cap.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round', type=int, choices=range(1, 6))
    parser.add_argument('--fight', choices=('i', 'ii', 'bh', 'bf', 'bf2', 'by', 'cd', 'ci', 'hr', 'fd', 'th', 'db2', 'sj', 'jk', 'ns2'), required=True)
    parser.add_argument('--frames', nargs='+', required=True, metavar='START:END')
    args = parser.parse_args()
    main(args.round, args.fight, args.frames)
