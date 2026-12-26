"""Overlay the verified REAL F1 correction only in a fresh public staging tree."""
import csv, hashlib, shutil, runpy
from pathlib import Path


def apply(public, appendix):
    folder = public/'f1_errata'
    folder.mkdir()
    for name in ['counts.csv','f1_changes.csv','external48.csv','paired_corrected.csv','check.py','fix.py','recheck.py','README.md']:
        src=appendix/name
        assert src.is_file() and not src.is_symlink()
        shutil.copyfile(src,folder/name)
    with (public/'source.csv').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='22ae63e5a0efe9a55339fe389d7abd70ebf0e6f55fc2d1014c7b6138f4b6fef5'
    # Only execute our reviewed local helper, never code from a transfer/archive.
    runpy.run_path(str(appendix/'fix.py'))['patch'](public/'post',folder)
    rows=(folder/'paired_corrected.csv').read_bytes()
    assert hashlib.sha256(rows).hexdigest()=='edf4b48d314b72fbffbbfa64e8631c6eb160a4cc68d89d4dd4dc00246a87536d'
    corrected=list(csv.DictReader(rows.decode().splitlines()))
    dest=public/'paired.csv';old=folder/'paired_original.csv'
    with dest.open() as f: source=list(csv.DictReader(f))
    assert len(corrected)==512 and len(source)>len(corrected)
    # assemble.py concatenates REAL alarm first, then REAL rank and synthetic groups.
    changed=0
    for a,b in zip(source,corrected):
        assert a.keys()==b.keys()
        diff={k for k in a if a[k]!=b[k]}
        assert diff<=({'lower','upper','stable','risk'} if a['metric'].startswith('F1') else set())
        changed+=bool(diff)
    assert changed==88
    dest.rename(old)
    with dest.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=source[0],lineterminator='\n');w.writeheader()
        w.writerows(corrected+source[len(corrected):])
