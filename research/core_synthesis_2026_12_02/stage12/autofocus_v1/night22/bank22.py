"""One detached batch. Preserve GPU completion even if the transfer fails."""
from pathlib import Path
import sys,hashlib,subprocess as sp

H=Path(__file__).resolve().parent
pins={
    "public22.py":"0921f7c566fdf725a8eecee977d243e0d4bd0b39a6585cd8c01a1fe9fd1ae02f",
    "signed22.py":"e878d483b19efe4c65b262d620a12eb5970b8f3c761f25f8b297fa0eb08613df",
    "background22.py":"c9c36d24b7086e55535faabaac9167ec707acdf34b147eeb21a1c1f9dd87f301",
    "direct22.py":"ea536177b3f3969bfcff53b8ec064289df741957d2c78e75da3a3fe79be74d14",
    "probe/done.json":"33b8427e528eccd2e54a393a5f5241eb77118df6d8e7659c989fb9b90bda9010",
}

if __name__=="__main__":
    assert __debug__ and all(hashlib.sha256((H/p).read_bytes()).hexdigest()==v for p,v in pins.items())
    assert not (H/"bank/done.json").exists()
    sp.run([sys.executable,"-IBu",H/"public22.py","bank",
            "76e16a0b9ae7ef2e0fc2f0f45529cf0925ad6e0a75536391f6f9c0f9d0a85384"],check=True)
    sp.run([sys.executable,"-IBu",H/"direct22.py","send","bank","directbank1"],check=True)
