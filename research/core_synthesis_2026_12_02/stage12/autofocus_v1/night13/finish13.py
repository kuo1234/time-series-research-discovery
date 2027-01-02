"""Linux: wait for detached launchers, retry missing receipts once, and aggregate."""
import os
from pathlib import Path
import selectors
import subprocess
import sys

PIN = '00fd26fc9c44d6a792e6fc7f67aa70d6e40675b06021d886b925f38fd9f1e486'


def finish():
    os.umask(0o077)
    with selectors.DefaultSelector() as events:
        for arg in sys.argv[1:]:
            try:
                fd = os.pidfd_open(int(arg))
            except ProcessLookupError:
                continue
            events.register(fd,selectors.EVENT_READ,arg)
        while events.get_map():
            for key,_ in events.select():
                print('exited',key.data,flush=True)
                events.unregister(key.fd)
                os.close(key.fd)
    for mode,n in [('primary',700),('full',1750),('vus',5250)]:
        if len(list(Path(mode).glob('*.json')))!=n:
            subprocess.run(['bash','run.sh','rankwork.py',mode,PIN],check=True)
        assert len(list(Path(mode).glob('*.json')))==n
    subprocess.run(['bash','run.sh','ranktables.py','tables',PIN,'report_complete',
                    'primary','full','vus'],check=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':
    finish()
