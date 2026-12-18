"""Time window selection without changing the preregistered scoring files."""
import time
import windows
import score_new

original = windows.select


def timed(*args):
    start = time.monotonic()
    picks, valid = original(*args)
    print("selection_seconds", time.monotonic()-start, valid.shape, flush=True)
    return picks, valid


windows.select = timed
score_new.main()
