# E-HYB amendment B1 — Stage B not run (decided after Stage A, before any Stage B data access)

The pre-registration (§3) did not say what to do when Stage A returns `NO_NONINFERIOR_CANDIDATE`.

Stage A selected H* = G_10. On the *read* SMD group, G_10 is already inferior to A0: −0.054, 95 % CI
[−0.080, −0.027], below the −0.02 margin. A Stage B test of P1 on new SMD channels would almost certainly return
`NONINFERIORITY_NOT_SHOWN`, and it would consume 50 of the 720 unread SMD channels, a scarce resource for future
confirmations.

**Decision:** Stage B is **not run**. The B0 v4 audit script (`ehyb_b0v4_audit.py`) and the Stage B metrics script
(`ehyb_stageB.py`) are committed for the record but were never executed. No SMD channel from the pool was
downloaded, content-tested, rendered, scored or label-read. The E-HYB outcome is the Stage A result alone, and no
improvement claim is made. This is a deviation from the sealed plan and is disclosed for the joint review.
