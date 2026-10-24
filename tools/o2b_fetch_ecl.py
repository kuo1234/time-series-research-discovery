"""Fetch only a bounded prefix of the pinned CC-BY-4.0 TSLib ECL CSV."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import urllib.request

REVISION = '2b66e59ee19dac8f6f19fb5d4997f289fdfea357'
URL = f'https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/{REVISION}/electricity/electricity.csv'
LIMIT = 8 * 1024 * 1024
ROWS = 1008


def fetch(destination):
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URL, headers={'Range': f'bytes=0-{LIMIT-1}'})
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 206 or not response.headers.get('Content-Range', '').startswith('bytes 0-'):
            raise RuntimeError('Server must honor bounded byte range; no full download fallback')
        content_range = response.headers['Content-Range']
        prefix = response.read(LIMIT + 1)
    if len(prefix) > LIMIT:
        raise RuntimeError('Byte budget exceeded')
    lines = prefix.splitlines(keepends=True)
    if len(lines) < ROWS + 2:
        raise RuntimeError('Bounded prefix is too short; do not increase budget automatically')
    selected = b''.join(lines[:ROWS+1])
    rows = list(csv.reader(io.StringIO(selected.decode('utf-8'))))
    if len(rows[0]) != 322 or len(rows) != ROWS+1:
        raise ValueError('Expected timestamp plus 321 channels and 1008 historical rows')
    (root/'ecl_prefix.csv').write_bytes(selected)
    metadata = {
        'url': URL, 'revision': REVISION, 'content_range': content_range,
        'downloaded_prefix_bytes': len(prefix), 'prefix_sha256': hashlib.sha256(prefix).hexdigest(),
        'selected_bytes': len(selected), 'selected_sha256': hashlib.sha256(selected).hexdigest(),
        'rows': ROWS, 'channels': rows[0][1:], 'first_timestamp': rows[1][0],
        'last_timestamp': rows[-1][0], 'fit_rows': [0,672], 'holdout_rows': [672,1008],
        'license': 'CC-BY-4.0',
        'attribution': 'Trindade, A. (2015), ElectricityLoadDiagrams20112014, UCI, DOI 10.24432/C58C86; TSLib processed forecasting derivative',
        'license_sources': ['https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014',
                            f'https://huggingface.co/datasets/thuml/Time-Series-Library/blob/{REVISION}/README.md'],
        'limits': 'Unlabeled historical forecasting data; normality NOT_PROVEN; original client-ID mapping and exact hourly aggregation unverified'
    }
    (root/'acquisition.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in metadata.items() if k != 'channels'}, indent=2))


if __name__ == '__main__':
    fetch(sys.argv[1])
