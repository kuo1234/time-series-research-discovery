"""Q2 on the exposed v4 CHECK bases: how often each case counts as aligned (both views)."""
from collections import Counter, defaultdict
import cells6 as K
d = K.ROOT / "fixed"; a = K.answers(d); n = defaultdict(Counter)
for q in K.lines(d / "queue.jsonl"): n[q["draw"], q["case"]]["pass" if K.aligned(q, a) else "stop"] += 1; n[q["draw"], q["case"]].update("view " + a[v["body"]] for v in q["views"])
for k, c in sorted(n.items()): print(*k, dict(c))
