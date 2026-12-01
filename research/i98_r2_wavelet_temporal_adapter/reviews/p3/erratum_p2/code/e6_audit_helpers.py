import hashlib
import subprocess


def ssh_sha(cmd):
    out = subprocess.run(["ssh", "kuo", cmd], capture_output=True, text=True, check=True).stdout
    return {l.split()[1].split("/")[-1]: l.split()[0] for l in out.splitlines() if l.strip()}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def parse(p):
    return {l.split()[1]: l.split()[0] for l in p.read_text().splitlines() if l.strip()}
