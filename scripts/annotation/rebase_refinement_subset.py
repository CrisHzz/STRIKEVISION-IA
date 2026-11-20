"""Rebase a reviewed refinement when the canonical action list is a subset.

This operation never creates identity decisions or edits the annotations.  It
archives the old derivatives, verifies every retained action against them,
and retains only already-audited identity frames needed by the new revision.
"""
import argparse
from collections import Counter
from pathlib import Path
import shutil

import numpy as np

from build_round2_refinement_masks import build
from prepare_round2_refinement import read, round_paths, save, sha


def rebase(round_number, fight):
    pose, _, dest, source = round_paths(round_number, fight)
    identity_path = dest / 'identity_decisions.json'
    exclusion_path = dest / 'joint_exclusions.json'
    report_path = dest / 'geometry_report.json'
    masks_path = dest / 'geometry_masks.npz'
    assert not (dest / 'overlay_inventory.json').exists(), 'Remove no inventory automatically.'
    current = read(source)
    identity, exclusion, report = read(identity_path), read(exclusion_path), read(report_path)
    current_sha, old_identity_sha = sha(source), sha(identity_path)
    assert identity['annotations_sha256'] != current_sha
    assert report['identity_decisions_sha256'] == exclusion['identity_decisions_sha256'] == old_identity_sha
    assert identity['pose_sha256'] == report['pose_sha256'] == sha(pose / 'pose.jsonl')
    assert identity['tracking_sha256'] == sha(pose / 'tracking.jsonl')
    assert report['joint_exclusions_sha256'] == sha(exclusion_path)
    assert identity['visual_review_complete'] and report['identity_audit_complete']
    assert current['revision'] > report['source_revision']
    margin = round(float(current['fps']) * .8 / 2)
    frames_required = {
        frame for item in current['actions']
        for frame in range(max(0, item['start_frame'] - margin),
                           min(current['frame_count'] - 1, item['end_frame'] + margin) + 1)
    }
    old_results = {item['action_id']: item for item in report['results']}
    assert len(old_results) == len(report['results'])
    with np.load(masks_path) as masks:
        old_ids = masks['action_ids'].tolist()
        assert old_ids == [item['action_id'] for item in report['results']]
        old_indices = {action_id: index for index, action_id in enumerate(old_ids)}
        assert len(old_indices) == len(old_ids)
        new_ids = [item['action_id'] for item in current['actions']]
        assert len(new_ids) == len(set(new_ids)) and set(new_ids) < set(old_ids)
        for item in current['actions']:
            old = old_results[item['action_id']]
            frame_list = masks['frame_indices'][old_indices[item['action_id']]]
            frame_list = frame_list[frame_list >= 0]
            assert old['label'] == item['label'] and old['fighter'] == item['fighter']
            assert old['actor_event_frames'] == item['end_frame'] - item['start_frame'] + 1
            assert [int(frame_list[0]), int(frame_list[-1])] == [
                max(0, item['start_frame'] - margin),
                min(current['frame_count'] - 1, item['end_frame'] + margin),
            ]
    decisions = {item['frame_index']: item for item in identity['frames']}
    assert frames_required <= decisions.keys()
    filtered_exclusions = []
    for item in exclusion['exclusions']:
        valid_f = [f for f in range(item['frames'][0], item['frames'][1] + 1) if f in frames_required]
        if not valid_f:
            continue
        runs = []
        for f in valid_f:
            if runs and runs[-1][1] == f - 1:
                runs[-1][1] = f
            else:
                runs.append([f, f])
        for rs, re in runs:
            filtered_exclusions.append({**item, 'frames': [rs, re]})
    history = dest / f"history_revision_{report['source_revision']}_{identity['annotations_sha256'][:12]}"
    history.mkdir(exist_ok=False)
    filenames = ['identity_decisions.json', 'joint_exclusions.json', 'geometry_report.json',
                 'geometry_masks.npz', 'v4_validation.json', 'v4_validation_masked_context.json',
                 'round4_refinement_final.md', 'round4_refinement_final.json']
    archived = {}
    for name in filenames:
        path = dest / name
        if path.is_file():
            shutil.copy2(path, history / name)
            assert sha(path) == sha(history / name)
            archived[name] = sha(path)
    shutil.copy2(source, history / 'canonical_revision_at_rebase.json')
    old_annotation_sha = identity['annotations_sha256']
    identity['annotations_sha256'] = current_sha
    identity['frames'] = [decisions[frame] for frame in sorted(frames_required)]
    identity['frames_individually_reviewed'] = len(identity['frames'])
    identity['decision_record_frames'] = len(identity['frames'])
    identity['unreviewed_required_frames'] = 0
    identity['verified_anchor_frames'] = [
        item['frame_index'] for item in identity['frames']
        if all(choice['status'] == 'verified' for choice in item['fighters'].values())
    ]
    identity['status_counts_by_fighter'] = {
        name: {status: sum(item['fighters'][name]['status'] == status for item in identity['frames'])
               for status in ('verified', 'unresolved', 'absent', 'wrong_person', 'duplicate')}
        for name in ('Max Holloway', 'Alexander Volkanovski')
    }
    identity['rebased_from_annotations_sha256'] = old_annotation_sha
    identity['rebased_from_identity_sha256'] = old_identity_sha
    identity['rebased_scope_note'] = 'No identity decision changed; retained audited frames are a subset.'
    save(identity_path, identity)
    exclusion['identity_decisions_sha256'] = sha(identity_path)
    exclusion['rebased_from_identity_sha256'] = old_identity_sha
    exclusion['exclusions'] = filtered_exclusions
    save(exclusion_path, exclusion)
    build(round_number, fight)
    with np.load(history / 'geometry_masks.npz') as old, np.load(masks_path) as new:
        old_index = {name: index for index, name in enumerate(old['action_ids'].tolist())}
        selected = [old_index[name] for name in new['action_ids'].tolist()]
        for key in old.files:
            if key == 'action_ids':
                continue
            before, after = old[key][selected], new[key]
            assert before.shape == after.shape and np.array_equal(before, after), key
    migration = {
        'scope': 'Subset rebase only; no source annotation or pose was altered.',
        'old_annotation_sha256': old_annotation_sha, 'new_annotation_sha256': current_sha,
        'old_revision': report['source_revision'], 'new_revision': current['revision'],
        'old_actions': len(old_ids), 'new_actions': len(new_ids),
        'removed_action_ids': sorted(set(old_ids) - set(new_ids)),
        'previously_audited_frames': len(decisions), 'needed_audited_frames': len(frames_required),
        'new_identity_sha256': sha(identity_path), 'new_masks_sha256': sha(masks_path),
        'old_derivative_hashes': archived, 'mask_arrays_equal_for_retained_actions': True,
        'training_ready': False,
    }
    save(dest / f"revision_{current['revision']}_rebase.json", migration)
    print(f"Round {round_number}: {len(old_ids)} -> {len(new_ids)} actions; "
          f"{len(frames_required)} already-audited context frames; retained arrays identical.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round', type=int, choices=range(1, 6))
    parser.add_argument('--fight', choices=('i', 'ii'), required=True)
    args = parser.parse_args()
    rebase(args.round, args.fight)
