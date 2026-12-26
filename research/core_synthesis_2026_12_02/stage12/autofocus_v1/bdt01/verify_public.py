"""Offline BDT01 verifier. Run a trusted, release-specific copy with python3 -IB.

Usage: verify_public.py DIR | verify_public.py ZIP SHA256
SHA256 is the trusted hex digest or a one-line sha256sum sidecar.
The template is deliberately unusable until the publisher embeds the schema.
No imports, extraction or execution from the package under examination.
"""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import sys
import zipfile

SCHEMA = {'README.md': {'sha256': '22fa00e323e51189cf5633b7c1f20eafccf7b9e971feea53aeb802ec007dccf3'}, 'REPORT.md': {'sha256': '8c927a02c988c6b2c8da8ea255c01b513ecf1d968110f3fef47ad5a92d851d0b'}, 'ablation.csv': {'sha256': 'd5993160114d05fa747ea884548529e34dc1502de73628fbcdf8394f03da4f9e', 'header': ['panel', 'arm', 'baseline', 'length_bin', 'before', 'kept', 'lost', 'new', 'after', 'net', 'recovered_B_back_only', 'recovered_B_other_only', 'recovered_B_both', 'novel_back_only', 'novel_other_only', 'novel_both', 'new_back_only', 'new_other_only', 'new_both', 'attribution_scope'], 'rows': 216, 'key': ['panel', 'arm', 'baseline', 'length_bin']}, 'actions.csv': {'sha256': '7d50b45bd8acf5a3b4d5b83a079ab6db8ab13ae8a107a42151103733b8e7d621', 'header': ['panel', 'arm', 'boxes', 'slots', 'primary', 'movable', 'valid_movable', 'b_eq_d', 'b_ne_d', 'T0', 'T1', 'T2', 'T3', 'KEEP_D', 'BACK_B', 'OTHER', 'other_multi_T', 'moved', 'distance', 'distance_1', 'distance_2', 'distance_3', 'other_offset_-2', 'other_offset_-1', 'other_offset_+1', 'other_offset_+2', 'boxes_moved_0', 'boxes_moved_1', 'boxes_moved_2', 'boxes_moved_3', 'boxes_moved_4', 'reason_PRIMARY', 'reason_SINGLE', 'reason_INVALID_EVIDENCE', 'reason_D_SUPPORTED', 'reason_WEAK', 'reason_AMBIGUOUS', 'reason_BACK_B', 'reason_OTHER', 'reason_scope', 'recovered_B_back_only', 'recovered_B_other_only', 'recovered_B_both', 'novel_back_only', 'novel_other_only', 'novel_both', 'new_back_only', 'new_other_only', 'new_both', 'back_yield', 'other_yield', 'loss_per_move', 'ratio_policy'], 'rows': 36, 'key': ['panel', 'arm']}, 'actual.csv': {'sha256': '9782bd4c0b1e75811e3d07d6047bb53ae83422da09052b7ce1f7ee1980a1f984', 'header': ['panel', 'arm', 'files', 'short_total', 'long_total', 'short_hit', 'long_hit', 'slots', 'normal', 'duplicate', 'moved', 'lost_B_short', 'lost_B_long', 'lost_D_short', 'lost_D_long', 'lost_D_only', 'recovered_B', 'novel', 'new_vs_D', 'new_D_long', 'net_vs_D', 'net_long_vs_D', 'short_rate', 'long_rate'], 'rows': 36, 'key': ['panel', 'arm']}, 'ceilings.csv': {'sha256': 'db7dcaa01908fe7f230bb3bd5fb189119c251888dab87c37b191ec75e4cfb969', 'header': ['panel', 'arm', 'stage', 'protection', 'files', 'complete_files', 'feasible', 'reason', 'feasible_files', 'infeasible_files', 'required_short', 'required_long', 'required_matched', 'deficit', 'no_edge', 'conflict', 'conflict_files', 'replay_checked', 'replay_failed', 'cut_checked', 'cut_failed', 'first_infeasible_files', 'lower', 'upper', 'moves', 'drop_short'], 'rows': 48, 'key': ['panel', 'arm', 'stage', 'protection']}, 'checks.csv': {'sha256': 'd63ea5de973ff74e990179a6d2e84d6f5bc2fc0acdc21c42a3fb976d9930c5e6', 'header': ['test', 'checked', 'passed', 'failed', 'skipped', 'reason'], 'rows': 17, 'key': ['test']}, 'config.json': {'sha256': '6f90911202203666daa5f8463f064977fd504f554f80ac1ed304e2b65b48b6cb'}, 'cost.csv': {'sha256': 'a36fb05375073fefb2b9579206a232d99016dea16d7f0a36463f5d1cb2ea93c0', 'header': ['panel', 'arm', 'wall_s', 'cpu_s', 'rss_KiB', 'read_bytes', 'write_bytes', 'scope', 'inclusive_wall_s', 'inclusive_cpu_s'], 'rows': 321, 'key': ['panel', 'arm']}, 'diagnostics.csv': {'sha256': '7cc5cd82e96ca55257225ab11f83c499e83100c9e91b7dc1595711072dd440e7', 'header': ['panel', 'arm', 'stage', 'target', 'files', 'reason', 'total', 'available', 'lost_here', 'single_slot_lost', 'D_SUPPORTED', 'WEAK', 'AMBIGUOUS', 'MIXED', 'UNCLASSIFIED', 'lost_back', 'lost_other', 'lost_both', 'hit_back', 'hit_other', 'hit_both'], 'rows': 64, 'key': ['panel', 'arm', 'stage', 'target']}, 'freeze.json': {'sha256': 'b48a69d78036733ea3e1dae7372caaa329b31028fc5ea08777e665ea18b46853'}, 'inventory.csv': {'sha256': '4dae35f4003f3087268e90b40e419e6e720b864e2b84ab7c5ee4a7a1febf8be0', 'header': ['panel', 'kind', 'expected', 'passed', 'missing', 'conflicts', 'version'], 'rows': 15, 'key': ['panel', 'kind']}, 'isolation.json': {'sha256': 'c27219445cacec6cae8ceb15bb066a72da1ced9fcb43e5f104712f2e2883603d'}, 'manifest.json': {'sha256': '5c35eb15e130195cc334964aaa39e0d68bbecf1941a8e1dcb5fbe65ec2a91bc2'}, 'opened.json': {'sha256': 'b4b8c244a05dff7fedf853b1c71390e2e2e99bbfb526f506ab60c4cb23f02cbc'}, 'pred_seal.json': {'sha256': '7b9d3cc4455bacc940f0cf69433dec19c101ee87ffd585ce1884dad60ac55e9a'}, 'protection.csv': {'sha256': '5ad80621e23cf468d0d52fa2754533c8dea3f9ffd2db85f0dff84b4d81b754c1', 'header': ['panel', 'arm', 'slots', 'normal', 'duplicate', 'moved', 'old_hit_slots_moved', 'old_same', 'old_normal', 'old_different', 'old_retained_elsewhere', 'old_replaced', 'lost_D_short', 'lost_D_long', 'lost_D_only', 'lost_UNION_short', 'lost_UNION_long', 'lost_back_only', 'lost_other_only', 'lost_both', 'lost_single_slot', 'lost_saved_by_P-B', 'lost_saved_by_P-T', 'lost_saved_by_B2', 'lost_saved_by_T2', 'old_long_slots_moved'], 'rows': 36, 'key': ['panel', 'arm']}, 'random_controls.csv': {'sha256': '1211c0c49cc47221efe9a32c4f8a5b631d9f5d2e91780c22991f9a7e510ec867', 'header': ['panel', 'arm', 'rep', 'short_total', 'long_total', 'short_hit', 'long_hit', 'slots', 'normal', 'duplicate', 'moved', 'lost_B_short', 'lost_B_long', 'lost_D_short', 'lost_D_long', 'lost_D_only', 'recovered_B', 'novel', 'new_vs_D', 'new_D_long', 'net_vs_D', 'lost_UNION_short', 'lost_UNION_long', 'KEEP_D', 'BACK_B', 'OTHER', 'other_multi_T', 'distance', 'boxes_moved_0', 'boxes_moved_1', 'boxes_moved_2', 'boxes_moved_3', 'boxes_moved_4', 'strata', 'unpermutable', 'draw_units', 'fixed_units', 'changed_vs_P', 'changed_slots_vs_P', 'old_hit_slots_moved', 'matched_moves', 'matched_types', 'zero_loss', 'keep_union', 'reps', 'identical_reps', 'zero_loss_reps', 'union_reps', 'union_ge_P_reps', 'status', 'short_hit_q025', 'short_hit_median', 'short_hit_q975', 'long_hit_q025', 'long_hit_median', 'long_hit_q975', 'lost_D_short_q025', 'lost_D_short_median', 'lost_D_short_q975', 'lost_D_long_q025', 'lost_D_long_median', 'lost_D_long_q975', 'recovered_B_q025', 'recovered_B_median', 'recovered_B_q975', 'novel_q025', 'novel_median', 'novel_q975', 'new_vs_D_q025', 'new_vs_D_median', 'new_vs_D_q975', 'net_vs_D_q025', 'net_vs_D_median', 'net_vs_D_q975', 'changed_vs_P_q025', 'changed_vs_P_median', 'changed_vs_P_q975', 'distance_q025', 'distance_median', 'distance_q975'], 'rows': 600, 'key': ['panel', 'arm', 'rep']}, 'retention.csv': {'sha256': '8692ab4db3f8dfaa375bbbc8e4e8fba3edc5eaea04bc8fdb906ebcaa4d66c631', 'header': ['panel', 'arm', 'baseline', 'length_bin', 'total', 'before', 'kept', 'lost', 'new', 'after', 'net'], 'rows': 216, 'key': ['panel', 'arm', 'baseline', 'length_bin']}, 'signals.csv': {'sha256': 'bfe643e2caa3bb9096aed3067e4c9c7ffca35a0ec6359bc85a4e1308d389628e', 'header': ['panel', 'arm', 'movable', 'valid', 'invalid', 'ref_pairs', 'shared_sum', 'shared_fraction', 'same8', 'zero_overlap', 'candidate_count', 'consistent', 'positive', 'negative', 'veto', 'margin_p0', 'margin_p25', 'margin_p50', 'margin_p75', 'margin_p100', 'invalid_ref4', 'invalid_ref12', 'invalid_refconv', 'invalid_neg', 'shape_invalid', 'invalid_reasons'], 'rows': 2, 'key': ['panel', 'arm']}, 'source_summary.csv': {'sha256': '25829274115332b7a3965e5b7e562f31c165af083acd7b324744af88471962a1', 'header': ['panel', 'arm', 'baseline', 'files', 'sources', 'net', 'files_up', 'files_down', 'files_equal', 'sources_up', 'sources_down', 'sources_equal', 'loo_min', 'loo_max', 'residual'], 'rows': 6, 'key': ['panel', 'arm', 'baseline']}, 'src/blind.py': {'sha256': 'acd2f36d777fe0f0b49cf0c32a2a190135751f8291246571563d3621199cb513'}, 'src/bounds.py': {'sha256': '0892101e227e3f6650e00aa53330ba71d4e18a9433ff94a840bf965c7dd11825'}, 'src/export_blind.py': {'sha256': '08698f42c0c31efadae0c0c5889bf22511b75d6c4472b40534e5782ed04c978b'}, 'src/geometry.py': {'sha256': 'c20eabf361cb12047dafd215ab8a10cb332aa04cb7798e4c1e8a2e687f2d2a1a'}, 'src/metrics.py': {'sha256': 'af3f1c26770cbdcd61ab85245cc7378aa821f1cb6dfca2b31864e6ebed1c1aeb'}, 'src/score.py': {'sha256': 'c077f68e6ba5336e290bc0e4a7522260fcd8eaee49c2d09df4a5e4c41966807e'}, 'src/seal.py': {'sha256': '43c0e6d6abdd8765d609f3afdd8d421c09783e724ae0301fcf96b4235f8b3594'}, 'src/selector.py': {'sha256': 'd0025decd8c452ceb739ae81a53f986ac36bca307dfb11fac792e7a77f39f8a5'}, 'src/validate_run.py': {'sha256': 'dd64d8bdd6125ca712f02dcc0e8aa03972581530b7f3665ad4e9924f87f34bcd'}, 'strata.csv': {'sha256': '0e88f0caf369e90734cf4327cc9bd005f5b5a4c45a517894de0dbc98e38286eb', 'header': ['panel', 'arm', 'length_bin', 'total', 'before', 'kept', 'lost', 'new', 'after', 'rate', 'old_hit_slots_moved', 'dense_lost_one', 'dense_recovered_one', 'reason'], 'rows': 180, 'key': ['panel', 'arm', 'length_bin']}, 'subset.csv': {'sha256': '56bd521cd1614f955ad2f87d5b7bdd752440e7e8ed6104320ede95ca2ddd74b6', 'header': ['panel', 'arm', 'same_predictions', 'complement_files', 'complement_short_total', 'complement_long_total', 'complement_short_hit', 'complement_long_hit', 'complement_slots', 'complement_moved', 'complement_recovered_B', 'complement_novel', 'complement_new_vs_D', 'complement_lost_D_short', 'complement_lost_D_long', 'added_set_symdiff', 'keep_D', 'keep_union', 'capacity', 'same_12', 'minimum_moves', 'reason'], 'rows': 18, 'key': ['panel', 'arm']}, 'targets.csv': {'sha256': '080f0dbbfeb55940de029b68cf7988b0466b215ad2f603fcccd35d22b193a849', 'header': ['panel', 'arm', 'B_only_total', 'B_only_found', 'B_only_single', 'B_only_2_5', 'B_only_found_single', 'B_only_found_2_5', 'novel_total', 'reference12_available', 'reference12_total', 'reference12_found', 'reference12_missing', 'other_novel', 'added_set_symdiff', 'old_hit_slots_moved', 'reason', 'keep_D', 'keep_union', 'capacity', 'same_12', 'minimum_moves', 'change'], 'rows': 36, 'key': ['panel', 'arm']}, 'tests/smoke.py': {'sha256': '387ba27afd1a0550312175391f0af454b9794dba87c38bb5981dab2aaf257631'}, 'tests/test_bounds.py': {'sha256': '1bea7864a40ac3a8047e8b8498a318869377c5a6143930cae5e4c50c801218ca'}, 'tests/test_metrics.py': {'sha256': '59f5fbd4105d0a6c245e2d2fdc9d6e2163f055e5bad6fe80b5e479939f540ab0'}, 'tests/test_package.py': {'sha256': '319363cb5cb692fb00c2ae61d63dcd0e24bf7ab836b10da34f5c3514badcc783'}, 'tests/test_seal.py': {'sha256': '2da056580c748bd010733de268fe8a34dd6cf3710f1e0a23c8806420fe9f7b5f'}, 'tests/test_selector.py': {'sha256': 'd92fea9f2b8ca90791fbc99df30ff723c05ba106b6f03d7704dc0190d2886be9'}, 'tests.json': {'sha256': '0c9e2c5445f104ba0d4f94f023ec8284e306a6b9f55f1c4bfa644909c32318ab'}, 'uncertainty.csv': {'sha256': '3f641b3581d70aefc47bb3ac31bd2419133fc34fa5b96bfa86a122c314e506c3', 'header': ['panel', 'arm', 'baseline', 'method', 'seed', 'sources', 'draws', 'zero_denominator', 'short_total', 'delta_pp', 'q025_pp', 'q975_pp', 'reason'], 'rows': 6, 'key': ['panel', 'arm', 'baseline']}}

SELF = 'verify_public.py'
SUMS = 'SHA256SUMS'
MAX_BYTES = 256 * 1024 * 1024
PRIVATE = set('private private_path raw_path file_path absolute_path source_path '
              'file_id file_key file_hash file_sha256 series_id series_key '
              'event_id slot_id raw_series raw_values raw_labels ground_truth '
              'timestamp time_index sample_index coordinates'.split())
UNKNOWN = {'', 'NA', 'N/A', 'UNKNOWN', 'NOT_RUN', 'NULL', 'NONE'}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def safe_name(name):
    # Canonical relative names only. Never normalize ambiguous aliases.
    for part in name.split('/'):
        require(re.fullmatch(r'[A-Za-z0-9_.-]+', part) and not part.endswith('.'),
                'unsafe member name')
        require(not re.fullmatch(r'CON|AUX|PRN|NUL|COM[1-9]|LPT[1-9]',
                                 part.split('.')[0], re.I), 'reserved member name')


def expected():
    require(isinstance(SCHEMA, dict) and SCHEMA, 'uninitialized trusted schema')
    require(not {SELF, SUMS}.intersection(SCHEMA), 'recursive trusted schema')
    names = set(SCHEMA) | {SELF, SUMS}
    for name in names:
        safe_name(name)
    require(len({n.lower() for n in names}) == len(names), 'ambiguous trusted paths')
    return names


def read_directory(root, names):
    dirs = {str(p.as_posix()) for n in names for p in Path(n).parents if p != Path('.')}
    files = {}
    remaining = MAX_BYTES

    def walk(path, prefix):
        nonlocal remaining
        with os.scandir(path) as entries:
            for entry in entries:
                name = prefix + entry.name
                safe_name(name)
                mode = entry.stat(follow_symlinks=False).st_mode
                if stat.S_ISDIR(mode):
                    require(name in dirs, 'extra directory')
                    walk(entry.path, name + '/')
                else:
                    require(stat.S_ISREG(mode), 'symlink or special member')
                    require(name in names and name not in files, 'unexpected member')
                    with open(entry.path, 'rb') as f:
                        data = f.read(remaining + 1)
                    remaining -= len(data)
                    require(remaining >= 0, 'package too large')
                    files[name] = data

    walk(root, '')
    require(files.keys() == names, 'missing member')
    return files


def external_digest(value, filename):
    value = str(value)
    if not re.fullmatch('[0-9a-fA-F]{64}', value):
        path = Path(value)
        require(stat.S_ISREG(path.lstat().st_mode) and path.stat().st_size <= 1024,
                'invalid digest file')
        line = path.read_text(encoding='utf-8').rstrip('\n')
        m = re.fullmatch(r'([0-9a-fA-F]{64})(?: [ *](.+))?', line)
        require(m and m[2] in (None, filename), 'invalid external digest record')
        value = m[1]
    return value.lower()


def read_zip(blob, sha256, names):
    require(digest(blob) == sha256, 'external SHA256 mismatch')
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        entries = {}
        remaining = MAX_BYTES
        for info in z.infolist():
            name = info.orig_filename
            safe_name(name)
            require(name == info.filename and name not in entries, 'duplicate or aliased ZIP member')
            require(name in names, 'unexpected ZIP member')
            require(stat.S_IFMT(info.external_attr >> 16) in (0, stat.S_IFREG)
                    and not (info.external_attr & 0x10), 'symlink or special ZIP member')
            require(not info.flag_bits & 1 and info.compress_type in
                    (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED), 'unsupported ZIP encoding')
            remaining -= info.file_size
            require(remaining >= 0, 'package too large')
            entries[name] = info
        require(entries.keys() == names, 'missing ZIP member')
        return {name: z.read(info) for name, info in entries.items()}


def check_record(row):
    """Only check identities implied by column names; unknowns are not zeros."""
    success = any(str(row.get(k, '')).strip().upper() in {'PASS', 'YES', 'TRUE', 'SUCCESS', '1'}
                  for k in ('status', 'result', 'success', 'verdict', 'execution_status'))
    if success:
        for key in ('status', 'result', 'success', 'verdict', 'execution_status',
                    'checked', 'passed', 'failed', 'before', 'kept', 'lost', 'new', 'after'):
            if key in row:
                require(str(row[key]).strip().upper() not in UNKNOWN, 'unknown reported as success')

    def numbers(*keys):
        if not all(k in row for k in keys):
            return None
        values = [str(row[k]).strip() for k in keys]
        if any(v.upper() in UNKNOWN for v in values):
            return None
        require(all(re.fullmatch('[0-9]+', v) for v in values), 'invalid count')
        return tuple(map(int, values))

    for total, left, right in (('before', 'kept', 'lost'), ('after', 'kept', 'new'),
                               ('new_vs_D', 'recovered_B', 'novel')):
        values = numbers(total, left, right)
        if values:
            require(values[0] == values[1] + values[2], 'inconsistent event counts')
    for found, total in (('B_only_found', 'B_only_total'), ('hits', 'denominator'),
                         ('reference12_found', 'novel_total')):
        values = numbers(found, total)
        if values:
            require(values[0] <= values[1], 'count exceeds total')
    values = numbers('checked', 'passed', 'failed')
    if values:
        checked, passed, failed = values
        skipped = numbers('skipped') or (0,)
        require(checked in (passed + failed, passed + failed + skipped[0]), 'inconsistent checks')
        require(not success or (passed > 0 and not failed), 'unverified success')


def check_csv(data, spec):
    reader = csv.reader(io.StringIO(data.decode('utf-8'), newline=''), strict=True)
    header = next(reader, None)
    require(header and header == spec['header'], 'CSV schema mismatch')
    fields = {h.strip().lower() for h in header}
    require('' not in fields and len(fields) == len(header) and fields.isdisjoint(PRIVATE),
            'duplicate, empty or private CSV column')
    # When a publisher supplies an explicit composite key, also enforce it
    # independently of the pinned file digest. Never guess dimensions.
    indices = [header.index(k) for k in spec.get('key', header)]
    seen = set()
    for values in reader:
        require(len(values) == len(header), 'CSV row width mismatch')
        key = tuple(values[i] for i in indices)
        require(key not in seen, 'duplicate CSV row or key')
        seen.add(key)
        check_record(dict(zip(header, values)))
    require(len(seen) == spec['rows'], 'CSV row count mismatch')


def json_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), 'duplicate JSON key')
    require(PRIVATE.isdisjoint(k.strip().lower() for k in obj), 'private JSON field')
    return obj


def check_package(files):
    require(files.keys() == expected(), 'member set mismatch')
    sums = {}
    for line in files[SUMS].decode('utf-8').splitlines():
        m = re.fullmatch(r'([a-fA-F0-9]{64}) [ *](.+)', line)
        require(m and m[2] not in sums, 'invalid or repeated checksum record')
        safe_name(m[2])
        sums[m[2]] = m[1].lower()
    require(sums.keys() == set(files) - {SUMS}, 'checksum coverage mismatch')
    require(files[SELF] == Path(__file__).read_bytes(), 'verifier differs from trusted copy')
    for name in sorted(sums):
        data = files[name]
        actual = digest(data)
        require(actual == sums[name], 'member checksum mismatch: ' + name)
        if name == SELF:
            continue
        spec = SCHEMA[name]
        if name.lower().endswith('.csv'):
            check_csv(data, spec)
        elif name.lower().endswith('.json'):
            json.loads(data.decode('utf-8'), object_pairs_hook=json_object,
                       parse_constant=lambda _: require(False, 'invalid JSON number'))
        require(actual == spec['sha256'], 'trusted digest mismatch: ' + name)


def verify(path, sha256=None):
    names = expected()
    path = Path(path)
    mode = path.lstat().st_mode
    if stat.S_ISDIR(mode):
        require(sha256 is None, 'directory must not have ZIP digest argument')
        files = read_directory(path, names)
    else:
        require(stat.S_ISREG(mode) and sha256 is not None, 'expected DIR or ZIP SHA256')
        wanted = external_digest(sha256, path.name)
        with path.open('rb') as stream:
            blob = stream.read(MAX_BYTES + 1)
        require(len(blob) <= MAX_BYTES, 'ZIP too large')
        files = read_zip(blob, wanted, names)
    check_package(files)


if __name__ == '__main__':
    if len(sys.argv) not in (2, 3):
        sys.exit('usage: python3 -IB verify_public.py DIR | ZIP SHA256')
    try:
        verify(*sys.argv[1:])
    except Exception as exc:
        sys.exit('REJECT: ' + ascii(str(exc)))
    print('OK: public package integrity only; no research outcome certified')
