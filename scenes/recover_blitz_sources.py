"""Recover deterministic SCWM input packages and verify them against M15."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
from time import perf_counter
import types
import sys

import numpy as np
from PIL import Image, __version__ as pillow_version


DATASET = Path('/mnt/dataset/models/StreamingCWM/m17-assets/dataset')
REFERENCE = Path('/mnt/dataset/results/cwm_membench_v1/mask_recovery_receipt.json')
OUTPUT = Path('/mnt/dataset/results/icml_final_blitz/D/recovered-scenes-r1')
CANARY_OUTPUT = OUTPUT.with_name('recovered-canary-v2-r1')
DISPATCHER_SHA = '9492fcb77143a7cfd2cd136678268f27d079149967b0fe787fdee03b78e9a456'
HARD_MANIFEST_SHA = 'b80e65ccb43aa877862ef758e248029a04b8d303bbf2a3fa2faffcc90a32a9a5'
CASES = ('rigid_02', 'transport_04', 'compose_03')
CANARY_CASES = ('static_11', 'static_12', 'state_02', 'state_03', 'state_04')
CANARY_RECIPE_SHA = 'c0172b96a7ff5e84e954ed1cd8a1bf306ac940fa8f2695c14f91280b7f98e05f'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def encoded_json(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()


def atomic_write(path, data):
    temporary = path.with_name('.' + path.name + '.next')
    temporary.write_bytes(data)
    temporary.replace(path)


def restore_manifest(out, cases):
    ids = [f'{track}_{index:02d}' for track in ('transport', 'compose') for index in range(1, 5)]
    value = dict(schema_version=1, seed_disjoint=True, planned_cases=8,
                 protocol='Cross-location transport and two-source composition',
                 cases=[cases[name] for name in ids], failures=[])
    raw = encoded_json(value)
    if sha(raw) != HARD_MANIFEST_SHA:
        raise ValueError('Recovered hard-dynamic manifest does not match M15')
    atomic_write(out / 'hard_dynamic_manifest.json', raw)


def validate_package(path, expected, reference, mask_file):
    row = json.loads((path / 'case.json').read_bytes())
    if row != expected:
        differences = sorted(k for k in row.keys() | expected.keys() if row.get(k) != expected.get(k))
        raise ValueError(f'{path.name}: regenerated case metadata differs: {differences}')
    anchor = path / 'first_frame.png'
    pixels = np.asarray(Image.open(anchor).convert('RGB'))
    if file_sha(anchor) != expected['anchor_sha256']:
        raise ValueError(f'{path.name}: regenerated anchor differs')
    if reference is not None and sha(pixels.tobytes()) != reference['anchor_rgb_sha256']:
        raise ValueError(f'{path.name}: regenerated RGB pixels differ')
    with np.load(path / mask_file, allow_pickle=False) as masks:
        mask_hashes = {k: sha(masks[k].tobytes()) for k in masks.files}
    if reference is not None and mask_hashes != reference['mask_array_sha256']:
        raise ValueError(f'{path.name}: regenerated evaluation masks differ')
    manifest = {}
    for name in ('case.json', 'first_frame.png', 'cameras.json', 'entities.jsonl', 'prompts/000.txt', mask_file):
        manifest[name] = file_sha(path / name)
    suffixes = ('depth.f32', 'semantic_id.png', 'instance_id.u16')
    for frame in range(row['conditioning_frames']):
        for suffix in suffixes:
            name = f'conditions/{frame:06d}.{suffix}'
            manifest[name] = file_sha(path / name)
    if len(json.loads((path / 'cameras.json').read_bytes())['frames']) != row['conditioning_frames']:
        raise ValueError(f'{path.name}: incomplete camera sidecar')
    with (path / 'entities.jsonl').open() as handle:
        if sum(1 for _ in handle) != row['conditioning_frames']:
            raise ValueError(f'{path.name}: incomplete entity sidecar')
    return manifest


def recover(task):
    name, expected, reference, output = task
    import build_canary

    start = perf_counter()
    final = output / name
    canary_v2 = name in CANARY_CASES
    mask_file = 'matched_masks.npz' if canary_v2 or name == 'rigid_02' else 'stress_masks.npz'
    with tempfile.TemporaryDirectory(prefix=f'.{name}-', dir=output) as tmp:
        work = Path(tmp)
        if final.exists():
            receipt = json.loads((final / 'recovery.json').read_bytes())
            if receipt['files'] != validate_package(final, expected, reference, mask_file):
                raise ValueError(f'{name}: restored package changed')
            return receipt
        if canary_v2:
            import upstream_build_canary_v2 as v2

            v2.build(next(spec for spec in v2.NEW if spec.cid == name), work)
        elif name == 'rigid_02':
            scene = next(s for s in build_canary.SCENES if s.case == name)
            build_canary.build_case(scene, work)
        else:
            # The original recipe imports three JSON utilities from its retired dispatcher.
            helper = types.ModuleType('plan_c9')
            helper.P = work
            helper.read = lambda path: json.loads(path.read_bytes())
            helper.save = lambda path, value: path.write_bytes(encoded_json(value))
            helper.sha = file_sha
            sys.modules['plan_c9'] = helper
            import upstream_build_hard_dynamic as hard

            hard.ROOT.mkdir(exist_ok=True)
            hard.build(next(s for s in hard.SPECS if s.key == name))
            (hard.ROOT / name).rename(work / name)
        package = work / name
        files = validate_package(package, expected, reference, mask_file)
        verification = 'Historical case metadata, anchor PNG/RGB and all annotation hashes matched'
        if reference is None:
            verification = 'Historical case metadata and anchor PNG matched; original renderer checked the masks'
        receipt = dict(case=name, seconds=perf_counter() - start, pillow=pillow_version,
                       dispatcher_sha256=DISPATCHER_SHA, anchor_sha256=files['first_frame.png'],
                       mitigation=verification,
                       conditioning_frames=expected['conditioning_frames'], files=files)
        atomic_write(package / 'recovery.json', encoded_json(receipt))
        package.rename(final)
        print('BLITZ_RECOVERED_CASE', name, expected['conditioning_frames'], files['first_frame.png'],
              file_sha(final / 'recovery.json'), flush=True)
        return receipt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES + CANARY_CASES, action='append')
    parser.add_argument('--canary-v2', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    selected = CANARY_CASES if args.canary_v2 else CASES
    if args.case and not set(args.case) <= set(selected):
        parser.error('Each case must belong to the selected recovery suite')
    output = args.output or (CANARY_OUTPUT if args.canary_v2 else OUTPUT)
    raw = (DATASET / 'canary_manifest.json').read_bytes()
    if sha(raw) != DISPATCHER_SHA:
        raise ValueError('Frozen SCWM scene manifest changed')
    cases = {row['case_id']: row for row in json.loads(raw)['cases']}
    reference = json.loads(REFERENCE.read_bytes())
    if reference['original_dispatcher']['sha256'] != DISPATCHER_SHA:
        raise ValueError('The annotation reference has another source manifest')
    import build_canary

    if file_sha(Path(build_canary.__file__)) != reference['recipe_sha256']['build_canary.py']:
        raise ValueError('Wrong source recipe: build_canary.py')
    output.mkdir(parents=True, exist_ok=True)
    if args.canary_v2:
        if file_sha(Path(__file__).with_name('upstream_build_canary_v2.py')) != CANARY_RECIPE_SHA:
            raise ValueError('Wrong source recipe: upstream_build_canary_v2.py')
    else:
        name = 'upstream_build_hard_dynamic.py'
        if file_sha(Path(__file__).with_name(name)) != reference['recipe_sha256'][name]:
            raise ValueError(f'Wrong source recipe: {name}')
        restore_manifest(output, cases)
    references = reference['cases']
    tasks = [(name, cases[name], references.get(name) if args.canary_v2 else references[name], output)
             for name in (args.case or selected)]
    with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
        summaries = list(pool.map(recover, tasks))
    for row in summaries:
        assert (output / row['case'] / 'recovery.json').is_file()
    print('BLITZ_RECOVERY_READY', sorted(row['case'] for row in summaries),
          CANARY_RECIPE_SHA if args.canary_v2 else HARD_MANIFEST_SHA, flush=True)


if __name__ == '__main__':
    main()
