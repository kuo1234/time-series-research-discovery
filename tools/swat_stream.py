"""Bounded, hash-gated streaming reader for the local SWaT XLSX inputs."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import numpy as np

MAIN = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
REL = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
PKG = '{http://schemas.openxmlformats.org/package/2006/relationships}'
TAGS = 'FIT101 LIT101 MV101 P101 P102 AIT201 AIT202 AIT203 FIT201 MV201 P201 P202 P203 P204 P205 P206 DPIT301 FIT301 LIT301 MV301 MV302 MV303 MV304 P301 P302 AIT401 AIT402 FIT401 LIT401 P401 P402 P403 P404 UV401 AIT501 AIT502 AIT503 AIT504 FIT501 FIT502 FIT503 FIT504 P501 P502 PIT501 PIT502 PIT503 FIT601 P601 P602 P603'.split()
LABELS = {'normal': 0, 'attack': 1}


def _strings(z):
    info = z.getinfo('xl/sharedStrings.xml')
    if info.file_size > 64 * 1024 * 1024:
        raise ValueError('shared strings XML exceeds 64 MiB')
    result = []
    with z.open(info) as f:
        root = None
        for event, si in ET.iterparse(f, events=('start', 'end')):
            if event == 'start' and root is None:
                root = si
                continue
            if event != 'end': continue
            if si.tag == MAIN + 'si':
                if len(result) >= 600000:
                    raise ValueError('shared string count exceeds cap')
                s = ''.join(t.text or '' for t in si.iter(MAIN + 't'))
                result.append(s)
                si.clear()
                root.clear()
    if sum(len(s) * 2 + 72 for s in result) > 256 * 1024 * 1024:
        raise ValueError('estimated shared-string memory exceeds 256 MiB')
    return result


def read_shared_strings(path):
    with ZipFile(path) as z:
        return _strings(z)


def normalize_labels(values):
    out = []
    for value in values:
        key = str(value).strip().casefold()
        if key not in LABELS:
            raise ValueError(f'unknown label token: {value!r}')
        out.append(LABELS[key])
    return np.asarray(out, dtype=np.int8)


def _sheet(z):
    wb = ET.fromstring(z.read('xl/workbook.xml'))
    rels = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
    targets = {r.attrib['Id']: r.attrib['Target'] for r in rels.findall(PKG + 'Relationship')}
    visible = [s for s in wb.findall('.//' + MAIN + 'sheet') if s.attrib.get('state', 'visible') == 'visible']
    if len(visible) != 1:
        raise ValueError('worksheet selection is ambiguous: expected exactly one visible worksheet')
    target = targets.get(visible[0].attrib.get(REL + 'id'))
    if not target:
        raise ValueError('worksheet relationship missing')
    from posixpath import normpath
    member = normpath(target.lstrip('/') if target.startswith('/') else 'xl/' + target)
    if not member.startswith('xl/worksheets/') or member not in z.namelist():
        raise ValueError('worksheet relationship target invalid')
    return member


def _col(ref):
    s = re.match(r'([A-Z]+)', ref.upper())
    if not s:
        raise ValueError('invalid cell reference')
    n = 0
    for c in s.group(1): n = n * 26 + ord(c) - 64
    return n - 1


def _cell_value(cell, strings):
    """Read a cell value, resolving shared strings only for non-label data."""
    if cell is None:
        return None
    value = cell.find(MAIN + 'v')
    if value is None:
        return None
    raw = value.text or ''
    if cell.attrib.get('t') == 's':
        try: index = int(raw)
        except ValueError as e: raise ValueError('invalid shared-string reference') from e
        if index < 0 or index >= len(strings): raise ValueError('shared-string reference outside table')
        return strings[index]
    return raw


def _dim(z, member):
    with z.open(member) as f:
        for _, e in ET.iterparse(f, events=('end',)):
            if e.tag == MAIN + 'dimension':
                ref = e.attrib.get('ref', '')
                end = ref.split(':')[-1]
                m = re.fullmatch(r'([A-Z]+)([0-9]+)', end)
                if not m: break
                rows, cols = int(m.group(2)), _col(end) + 1
                if rows > 1_000_000 or cols != 53:
                    raise ValueError('declared worksheet dimensions exceed schema bounds')
                return rows, cols
    raise ValueError('worksheet dimension missing or invalid')


def _timestamp(value, cell_type, epoch1904):
    if value is None: raise ValueError('missing timestamp')
    if cell_type == 'd':
        text = value.strip()
        try: parsed = dt.datetime.fromisoformat(text.replace('Z', '+00:00'))
        except ValueError as e: raise ValueError('invalid ISO timestamp') from e
    else:
        try:
            serial = float(value)
            if not math.isfinite(serial): raise ValueError
            days = math.floor(serial)
            seconds = (serial - days) * 86400
            if not epoch1904 and days == 60: raise ValueError  # Excel's fictitious 1900-02-29
            if abs(seconds - round(seconds)) > 1e-3: raise ValueError
            base = dt.datetime(1904, 1, 1) if epoch1904 else dt.datetime(1899, 12, 30)
            parsed = base + dt.timedelta(days=days, seconds=round(seconds))
        except (ValueError, OverflowError):
            parsed = None
        if parsed is None:
            text = value.strip()
            parsed = None
            for fmt in ('%d/%m/%Y %I:%M:%S %p', '%Y-%m-%d %H:%M:%S', '%Y-%m-%dT%H:%M:%S'):
                try: parsed = dt.datetime.strptime(text, fmt); break
                except ValueError: pass
            if parsed is None:
                try: parsed = dt.datetime.fromisoformat(text.replace('Z', '+00:00'))
                except ValueError: pass
            if parsed is None: raise ValueError('timestamp does not match a frozen format')
    if parsed.microsecond or parsed.tzinfo and parsed.utcoffset() and parsed.utcoffset().total_seconds() % 60:
        raise ValueError('timestamp is not exact to the second')
    if parsed.tzinfo: parsed = parsed.astimezone(dt.timezone.utc).replace(tzinfo=None)
    return int((parsed - dt.datetime(1970, 1, 1)).total_seconds())


def parse_workbook(path, outprefix, expected_sha256, allow_labels: bool) -> dict:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): digest.update(block)
    if digest.hexdigest().lower() != str(expected_sha256).lower():
        raise ValueError('SHA-256 mismatch; workbook not parsed')
    prefix = Path(outprefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path) as z:
        strings = _strings(z)
        member = _sheet(z)
        capacity, columns = _dim(z, member)
        if capacity <= 2: raise ValueError('declared rows cannot contain data')
        nmax = capacity - 2
        if nmax * columns * 8 + nmax * 12 > 2 * 1024**3: raise ValueError('scratch output exceeds 2 GiB')
        numeric_path, time_path, labels_path = (Path(str(prefix) + s) for s in ('.numeric.npy', '.timestamps.npy', '.label_refs.npy'))
        values = np.lib.format.open_memmap(numeric_path, mode='w+', dtype='float64', shape=(nmax, 51))
        times = np.lib.format.open_memmap(time_path, mode='w+', dtype='int64', shape=(nmax,))
        refs = np.lib.format.open_memmap(labels_path, mode='w+', dtype='int32', shape=(nmax,))
        values[:] = np.nan; times[:] = 0; refs[:] = -1
        epoch1904 = False
        wb = ET.fromstring(z.read('xl/workbook.xml'))
        pr = wb.find(MAIN + 'workbookPr')
        if pr is not None: epoch1904 = pr.attrib.get('date1904', '0').lower() in ('1', 'true')
        header = None; count = 0; previous_row = 2
        with z.open(member) as f:
            data_node = None
            for event, row in ET.iterparse(f, events=('start', 'end')):
                if event == 'start' and row.tag == MAIN + 'sheetData':
                    data_node = row
                    continue
                if event == 'start' or row.tag != MAIN + 'row': continue
                rn = int(row.attrib['r'])
                if rn > 2 and rn != previous_row + 1:
                    raise ValueError(f'blank or omitted interior worksheet row before Excel row {rn}')
                cells = { _col(c.attrib['r']): c for c in row.findall(MAIN + 'c') }
                if rn == 2:
                    fields = []
                    for j in range(53):
                        c = cells.get(j); v = c.find(MAIN + 'v') if c is not None else None
                        if c is not None and c.attrib.get('t') == 's' and v is not None:
                            fields.append(_cell_value(c, strings).strip())
                        elif c is not None and c.attrib.get('t') == 'inlineStr':
                            fields.append(''.join(t.text or '' for t in c.iter(MAIN + 't')).strip())
                        else: fields.append((v.text or '').strip() if v is not None else '')
                    if fields[0] != 'Timestamp' or fields[1:52] != TAGS or fields[52] != 'Normal/Attack':
                        raise ValueError('header schema/order mismatch')
                    header = rn
                elif rn > 2:
                    if header is None: raise ValueError('header row 2 missing')
                    if count >= nmax: raise ValueError('actual rows exceed declared dimension')
                    def raw(c):
                        if c is None: return None, None
                        typ = c.attrib.get('t'); v = c.find(MAIN + 'v')
                        if typ == 'inlineStr': return ''.join(t.text or '' for t in c.iter(MAIN + 't')), typ
                        return (v.text if v is not None else None), typ
                    timestamp_cell = cells.get(0)
                    tv, tt = raw(timestamp_cell)
                    if timestamp_cell is not None and timestamp_cell.attrib.get('t') == 's': tv, tt = _cell_value(timestamp_cell, strings), 'shared'
                    times[count] = _timestamp(tv, tt, epoch1904)
                    for j in range(51):
                        numeric_cell = cells.get(j+1)
                        val, typ = raw(numeric_cell)
                        if numeric_cell is not None and numeric_cell.attrib.get('t') == 's': val = _cell_value(numeric_cell, strings)
                        if val is None or val == '': continue
                        try: values[count, j] = float(val)
                        except ValueError as e: raise ValueError(f'nonnumeric value at Excel row {rn}, column {j+2}') from e
                    label = cells.get(52)
                    # In label-blind mode, read only the shared-string index token. Never resolve its text.
                    if label is not None and label.attrib.get('t') == 's':
                        lv = label.find(MAIN + 'v')
                        if lv is not None:
                            refs[count] = int(lv.text)
                            if refs[count] < 0 or refs[count] >= len(strings): raise ValueError('label reference outside shared strings')
                    elif label is not None:
                        raise ValueError('label cell is not a shared-string reference')
                    count += 1
                    if count % 50000 == 0:
                        print(f'{path.name}: parsed {count} rows', flush=True)
                if rn >= 2: previous_row = rn
                row.clear()
                if data_node is not None: data_node.clear()
        if header != 2: raise ValueError('header row 2 missing')
        if count == 0: raise ValueError('no data rows')
        # Timestamp sequence is preserved exactly; record anomalies without filling or dropping rows.
        ts = np.asarray(times[:count]); delta = np.diff(ts)
        label_counts = None
        if allow_labels:
            decoded = []
            for ref in refs[:count]:
                ref = int(ref)
                if ref < 0 or ref >= len(strings): raise ValueError('label reference outside shared strings')
                decoded.append(strings[ref])
            normalized = normalize_labels(decoded)
            label_counts = {'normal': int((normalized == 0).sum()), 'attack': int((normalized == 1).sum())}
        finite = np.isfinite(values[:count]); nonfinite = np.isinf(values[:count]); missing = np.isnan(values[:count])
        stats = []
        for j, name in enumerate(TAGS):
            col = np.asarray(values[:count, j]); good = col[np.isfinite(col)]
            stats.append({'tag': name, 'finite': int(finite[:, j].sum()), 'missing': int(missing[:, j].sum()), 'nonfinite': int(nonfinite[:, j].sum()), 'min': float(good.min()) if good.size else None, 'max': float(good.max()) if good.size else None, 'constant': bool(good.size and good.min() == good.max())})
        for a in (values, times, refs): a.flush()
        breaks = np.flatnonzero(delta != 1) + 1
        bounds = np.r_[0, breaks, count]
        segments = [{'start_row_index': int(a), 'end_row_index_exclusive': int(b), 'start_timestamp': int(ts[a]), 'end_timestamp': int(ts[b-1])} for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
        kinds = {t: ('measurement' if re.match(r'^(?:AIT|FIT|LIT|PIT|DPIT)', t) else 'actuator' if re.match(r'^(?:P\d|MV\d|UV\d)', t) else 'unknown') for t in TAGS}
        summary = {'header_row': 2, 'declared_rows': capacity, 'row_count': count, 'excel_row_mapping': 'Excel row = raw_index + 3; omitted interior rows are rejected', 'tags': TAGS, 'tag_kinds': kinds, 'label_counts': label_counts, 'timestamps': {'start': int(ts[0]), 'end': int(ts[-1]), 'duplicates': int((delta == 0).sum()), 'backwards': int((delta < 0).sum()), 'gaps': int((delta > 1).sum()), 'segments': segments, 'min_step_seconds': int(delta.min()) if delta.size else None, 'max_step_seconds': int(delta.max()) if delta.size else None}, 'numeric_stats': stats}
        summary_path = Path(str(prefix) + '.summary.json')
        summary_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        del values, times, refs
        return {'numeric_path': str(numeric_path), 'timestamps_path': str(time_path), 'label_refs_path': str(labels_path), 'summary_path': str(summary_path), 'row_count': count, **summary}
