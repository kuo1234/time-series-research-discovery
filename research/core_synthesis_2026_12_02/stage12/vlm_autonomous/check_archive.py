"""Validate a downloaded release before extraction and rerun the offline checks."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess,sys,zipfile,stat,os


def check(path):
    assert __debug__ and path.name in ('rel4_bridge_cpu_v1.zip','rel4_autonomous_history_v1.zip')
    digest=sha256(path.read_bytes()).hexdigest()
    assert Path(str(path)+'.sha256').read_text()==digest+'  '+path.name+'\n'
    with TemporaryDirectory(dir=os.environ.get('CHECK_DIR')) as tmp:
        with zipfile.ZipFile(path) as z:
            assert len(set(z.namelist()))==len(z.namelist())
            for f in z.infolist():
                parts=f.filename.rstrip('/').split('/')
                assert len(parts) in (1,2,3) and parts[0]==path.stem
                assert len(parts)<3 or parts[1]=='code'
                assert all(p and not p.startswith('.') and '\\' not in p for p in parts)
                assert not stat.S_ISLNK(f.external_attr>>16)
                assert not f.is_dir() or parts in ([path.stem],[path.stem,'code'])
            assert z.testzip() is None
            z.extractall(tmp)
        root=Path(tmp)/path.stem
        subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=root,check=True,stdout=subprocess.DEVNULL)
        cmd=[sys.executable,'-IB','verify_public.py']
        subprocess.run(cmd+[str(path.resolve())],cwd=root,check=True)
        for name in ['source.csv','paired.csv','manifest.json','verify.log','SHA256SUMS']:
            p=root/name
            b=p.read_bytes()
            p.write_bytes((b'1' if b.startswith(b'0') else b'0')+b[1:] if name=='SHA256SUMS' else b+b'!')
            result=subprocess.run(cmd,cwd=root,capture_output=True)
            assert result.returncode!=0 and b'AssertionError' in result.stderr
            p.write_bytes(b)
    print(path.name,path.stat().st_size,digest,'CRC, SHA-256, rebuild and 5 rejections PASS')


if __name__=='__main__':
    check(Path(sys.argv[1]))
