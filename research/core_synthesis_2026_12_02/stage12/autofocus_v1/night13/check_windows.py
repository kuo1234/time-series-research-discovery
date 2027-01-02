"""Run the pinned synthetic unit tests using the Windows replay adapter."""
from pathlib import Path
import sys
import types
import unittest
from replay_cuda import portable


if __name__=='__main__':
    root = Path(sys.argv[1]).resolve()
    module = types.ModuleType('d13_gate')
    # Geometry, controls and pairing only. No engine, model or datasets loaded.
    module.__dict__.update(portable(root,None,None))
    sys.modules['d13_gate'] = module
    tests = unittest.defaultTestLoader.discover(str(root))
    result = unittest.TextTestRunner().run(tests)
    assert result.testsRun==8 and not result.skipped and result.wasSuccessful()
