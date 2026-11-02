"""Contract tests for rxf_sets (run: python test_rxf_sets.py <path to MM-D mmd_score.py>)."""
import ast, sys, numpy as np, hashlib
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import rxf_sets as R
src = open(sys.argv[1]).read(); node = [x for x in ast.parse(src).body if isinstance(x, ast.FunctionDef) and x.name == "rx_sets"][0]
ns = {"np": np, "hashlib": hashlib, "SEED": 20261101, "OVL": 3}; exec(ast.get_source_segment(src, node), ns)
ok = 0
for n in (15, 17, 22, 25, 64, 261):
    for f in ("A3Benchmark-TS1", "art_daily_jumpsup", "Twitter_volume_UPS"):
        for d in range(5):
            assert R.rx_sets(n, f, d) == ns["rx_sets"](n, f, d); ok += 1            # verbatim parity with MM-D
            rxf = R.rxf_sets(n, f, d); assert rxf == R.rxf_sets(n, f, d)            # deterministic
            for i in range(n):
                O = {j for j in range(n) if j != i and abs(i - j) <= 3}; ovl = [j for j in range(n) if abs(i - j) > 3]
                V = set(rxf[i]); assert i not in V and O <= V                         # self excluded, overlap kept
                assert len(V) == len(ovl) >= 3                                         # cardinality == OEWK
                assert len(V - O) == len(ovl) - len(O)                                 # exactly e_i far windows dropped
            ok += 1
# RXF draws differ from each other and from RX on a long series
a, b = R.rxf_sets(261, "x", 0), R.rxf_sets(261, "x", 1); assert a != b; assert a != R.rx_sets(261, "x", 0)
print("RXF_CONTRACT_PASS", ok)
