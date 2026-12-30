"""Checkpoint only joint-review sheets actually inspected by the reviewer."""

import argparse

from prepare_round2_refinement import read, round_paths, save, sha


def main(round_number, fight, sheet_numbers, flags):
    _, _, destination, _ = round_paths(round_number, fight)
    path = destination / 'joint_review_progress.json'
    prior = read(path) if path.is_file() else None
    # Continue to inspect the same base union after conservative exclusions
    # change the current masks. The archived base is verified by hash.
    mask_hash = prior['base_masks_sha256'] if prior else sha(destination / 'geometry_masks.npz')
    base_masks = destination / f'joint_review_base_masks_{mask_hash}.npz'
    if prior and base_masks.is_file():
        assert sha(base_masks) == mask_hash
    else:
        assert sha(destination / 'geometry_masks.npz') == mask_hash
    identity_hash = sha(destination / 'identity_decisions.json')
    base = destination / 'joint_review_overlays' / mask_hash
    manifest = read(base / 'manifest.json')
    assert manifest['base_masks_sha256'] == mask_hash
    assert manifest['identity_decisions_sha256'] == identity_hash
    sheets = {int(item['file'].split('_')[1]) // 16: item for item in manifest['sheets']}
    assert set(sheet_numbers) <= set(sheets)
    if prior:
        progress = prior
        assert progress['base_masks_sha256'] == mask_hash
        assert progress['identity_decisions_sha256'] == identity_hash
    else:
        progress = {
            'schema_version': 1, 'base_masks_sha256': mask_hash,
            'identity_decisions_sha256': identity_hash,
            'reviewed_sheet_indices': [], 'flagged_intervals': [],
            'visual_approval': False, 'training_ready': False,
        }
    reviewed = set(progress['reviewed_sheet_indices']) | set(sheet_numbers)
    inspected_frames = {frame for index in reviewed for frame in sheets[index]['frames']}
    for flag in flags:
        start, end, fighter, reason = flag.split(':', 3)
        start, end = int(start), int(end)
        assert start <= end and set(range(start, end + 1)) <= inspected_frames
        assert fighter in manifest['fighters_and_colors'] and reason.strip()
        item = {'frames': [start, end], 'fighter': fighter,
                'reason': reason.strip(), 'status': 'needs_closer_review'}
        if item not in progress['flagged_intervals']:
            progress['flagged_intervals'].append(item)
    progress['reviewed_sheet_indices'] = sorted(reviewed)
    progress['reviewed_frames'] = len(inspected_frames)
    progress['required_frames'] = manifest['frame_count']
    progress['reviewed_sheets'] = len(reviewed)
    progress['required_sheets'] = len(sheets)
    progress['next_sheet_index'] = min(set(sheets) - reviewed, default=None)
    save(path, progress)
    print(f"Reviewed {len(inspected_frames)}/{manifest['frame_count']} frames; "
          f"{len(reviewed)}/{len(sheets)} sheets; "
          f"{len(progress['flagged_intervals'])} flagged intervals. "
          f"Next sheet index: {progress['next_sheet_index']}.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round', type=int, choices=range(1, 6))
    parser.add_argument('--fight', choices=('i', 'ii', 'bh', 'bf', 'bf2', 'by', 'cd', 'ci', 'hr', 'fd', 'th', 'db2', 'sj', 'jk', 'ns2'), required=True)
    parser.add_argument('--sheets', type=int, nargs='+', required=True)
    parser.add_argument('--flag', action='append', default=[],
                        help='start:end:fighter:reason; frames must have been inspected')
    args = parser.parse_args()
    main(args.round, args.fight, args.sheets, args.flag)
