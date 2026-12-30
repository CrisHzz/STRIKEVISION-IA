"""Save identity decisions for inspected frames and regenerate geometry masks."""
import argparse
import json

from build_round2_refinement_masks import build
from prepare_round2_refinement import FIGHT_FIGHTERS, ROOT, read, round_paths, save, sha


def commit(round_number, ranges, fight='i', replace_unresolved=False, replace_reviewed=False):
    pose, rgb, destination, source = round_paths(round_number, fight)
    inventory = read(destination / 'overlay_inventory.json')
    expected_hashes = {
        'annotations_sha256': sha(source),
        'pose_sha256': sha(pose / 'pose.jsonl'),
        'tracking_sha256': sha(pose / 'tracking.jsonl'),
    }
    assert all(inventory[key] == value for key, value in expected_hashes.items())
    path = destination / 'identity_decisions.json'
    saved = read(path) if path.exists() else {**expected_hashes, 'frames': []}
    assert all(saved[key] == value for key, value in expected_hashes.items())
    manifest = read(rgb / 'manifest.json')
    decisions = {entry['frame_index']: entry for entry in saved['frames']}
    required = {f for a in inventory['actions'] for f in range(a['review_window'][0], a['review_window'][1] + 1)}
    with (pose / 'pose.jsonl').open(encoding='utf-8') as stream:
        rows = {}
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                rows[(row['frame_index'], str(row['fighter_id']))] = (line_number, row)
    fighter_a, fighter_b = FIGHT_FIGHTERS[fight]
    for first, last, slot_a, slot_b in ranges:
        assert 0 <= first <= last < inventory['frame_count']
        for frame in range(first, last + 1):
            if frame not in required:
                continue
            sheet = manifest['sheets'][frame // 16]['file']
            assert (destination / 'overlays' / sheet).is_file()
            fighters = {}
            for name, slot in ((fighter_a, slot_a), (fighter_b, slot_b)):
                if slot in ('1', '2'):
                    line_number, row = rows[(frame, slot)]
                    if not row['visible'] or row['track_id'] < 0:
                        raise ValueError(f'Frame {frame}, slot {slot}, {name}: no visible track to verify.')
                    fighters[name] = {
                        'status': 'verified', 'line_1based': line_number, 'fighter_id': slot,
                        'track_id': row['track_id'], 'segment_id': f'r{round_number}_{first}_{last}',
                    }
                else:
                    assert slot in ('absent', 'wrong_person', 'duplicate', 'unresolved')
                    fighters[name] = {'status': slot}
            assert slot_a != slot_b or slot_a not in ('1', '2')
            decision = {
                'frame_index': frame,
                'fighters': fighters,
                'overlay_sheet': sheet,
                'review_status': 'visually_reviewed',
                'evidence_sources': [
                    (destination / 'overlays' / sheet).relative_to(ROOT).as_posix(),
                ],
            }
            if frame in decisions and decisions[frame] != decision:
                previous = decisions[frame]
                previous_unresolved = all(
                    previous.get('fighters', {}).get(name, {}).get('status') == 'unresolved'
                    for name in (fighter_a, fighter_b)
                ) and previous.get('review_status') == 'not_individually_reviewed'
                previous_reviewed = previous.get('review_status') in {
                    'anchor_inspected', 'visually_reviewed'
                }
                may_replace = (
                    (replace_unresolved and previous_unresolved)
                    or (replace_reviewed and previous_reviewed)
                )
                if not may_replace:
                    raise ValueError(
                        f'Existing decision at frame {frame} differs. '
                        'Review the conflict; use an explicit replacement flag only for a confirmed correction.'
                    )
            decisions[frame] = decision
    saved['frames'] = [decisions[frame] for frame in sorted(decisions)]
    reviewed_frames = [
        item for item in saved['frames']
        if item.get('review_status') in {'anchor_inspected', 'visually_reviewed'}
    ]
    saved['frames_individually_reviewed'] = len(reviewed_frames)
    saved['decision_record_frames'] = len(decisions)
    saved['unreviewed_required_frames'] = len(required - {item['frame_index'] for item in reviewed_frames})
    saved['verified_anchor_frames'] = [
        item['frame_index'] for item in reviewed_frames
        if all(item['fighters'][name]['status'] == 'verified'
               for name in (fighter_a, fighter_b))
    ]
    saved['status_counts_by_fighter'] = {
        name: {
            status: sum(item['fighters'][name]['status'] == status for item in reviewed_frames)
            for status in ('verified', 'unresolved', 'absent', 'wrong_person', 'duplicate')
        }
        for name in (fighter_a, fighter_b)
    }
    saved['visual_review_complete'] = (
        len(decisions) == len(required)
        and len(reviewed_frames) == len(required)
    )
    saved['visual_approval'] = False
    saved['training_ready'] = False
    save(path, saved)
    build(round_number, fight)
    report = read(destination / 'geometry_report.json')
    completed = sum(action['identity_audit_complete'] for action in report['results'])
    print(
        f'Visually reviewed frames: {len(reviewed_frames)}/{len(required)} '
        f'({len(required - {item["frame_index"] for item in reviewed_frames})} pending). '
        f'Completed identity windows: {completed}/{report["actions"]}.'
    )
    if completed < report['actions']:
        for action, result in zip(inventory['actions'], report['results'], strict=True):
            if not result['identity_audit_complete']:
                first, last = action['review_window']
                reviewed_indices = {item['frame_index'] for item in reviewed_frames}
                frame = next(f for f in range(first, last + 1) if f not in reviewed_indices)
                sheet = manifest['sheets'][frame // 16]['file']
                print(f'Next pending frame: {frame} ({sheet}, window {first}-{last}).')
                break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round', type=int, choices=range(1, 6), required=True)
    parser.add_argument('--fight', choices=('i', 'ii', 'bh', 'bf', 'bf2', 'by', 'cd', 'ci', 'hr', 'fd', 'th', 'db2', 'sj', 'jk', 'ns2'), default='i')
    parser.add_argument(
        '--replace-unresolved', action='store_true',
        help='replace only generated not-individually-reviewed placeholders with inspected decisions',
    )
    parser.add_argument(
        '--replace-reviewed', action='store_true',
        help='replace a prior reviewed identity assignment after re-auditing its visual evidence',
    )
    parser.add_argument('span', nargs='+', help='first:last:Holloway slot or status:Volkanovski slot or status')
    args = parser.parse_args()
    spans = []
    for item in args.span:
        start, end, holloway, volkanovski = item.split(':')
        spans.append((int(start), int(end), holloway, volkanovski))
    commit(args.round, spans, args.fight, args.replace_unresolved, args.replace_reviewed)
