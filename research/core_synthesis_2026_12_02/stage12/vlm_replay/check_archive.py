"""Verify the paired assets before extraction; exercise the offline verifier on isolated copies."""
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
import os,stat,subprocess,sys,zipfile


def check(path):
    if not __debug__:
        raise RuntimeError('Assertions required')
    assert path.name=='rel4_autonomous_history_replay_v1_1.zip'
    h=sha256(path.read_bytes()).hexdigest()
    assert Path(str(path)+'.sha256').read_text()==h+'  '+path.name+'\n'
    with TemporaryDirectory(dir=os.environ.get('CHECK_DIR')) as tmp:
        with zipfile.ZipFile(path) as z:
            assert len(set(z.namelist()))==len(z.namelist())
            for f in z.infolist():
                parts=f.filename.split('/')
                assert parts[0]==path.stem and len(parts) in (2,3,4)
                assert len(parts)==2 or parts[1]=='code'
                assert all(p and not p.startswith('.') and '\\' not in p for p in parts)
                assert not stat.S_ISLNK(f.external_attr>>16) and not f.is_dir()
            assert not z.testzip()
            z.extractall(tmp)
        root=Path(tmp)/path.stem
        subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=root,stdout=subprocess.DEVNULL,check=True)
        cmd=[sys.executable,'-IB','verify_public.py']
        subprocess.run(cmd+[str(path.resolve())],cwd=root,check=True)
        gate=subprocess.check_output([sys.executable,'-IB','code/rel4_h_review/gate.py','.'],cwd=root)
        assert gate==(root/'joint_gate.json').read_bytes()
        sums=root/'SHA256SUMS'
        original=sums.read_bytes()
        # For the final three checks, recompute the edited member's internal hash, too.
        for name in ('verify.log','source.csv','guard.csv','joint_gate.json','mk.csv'):
            f=root/name
            before=f.read_bytes()
            after=before+b'!'
            if name=='verify.log':
                f.unlink()
            else:
                f.write_bytes(after)
            if name not in ('verify.log','source.csv'):
                sums.write_bytes(original.replace(sha256(before).hexdigest().encode(),sha256(after).hexdigest().encode()))
            test=subprocess.run(cmd,cwd=root,capture_output=True)
            assert test.returncode and b'AssertionError' in test.stderr,name
            f.write_bytes(before)
            sums.write_bytes(original)
    print(path.name,path.stat().st_size,h,'CRC + SHA-256 + offline + gate + five rejections PASS')


if __name__=='__main__':
    check(Path(sys.argv[1]))
