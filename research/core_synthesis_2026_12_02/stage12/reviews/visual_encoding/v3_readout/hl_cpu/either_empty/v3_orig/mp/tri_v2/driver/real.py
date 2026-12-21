"""R_NEW is unavailable. Preserve the lazy import used by old.cohorts."""
import cohorts


def status():
    return dict(version="tri-v2", batch="R_NEW", status="NOT_RUN", candidates=0, eligible_independent=False,
                reason="No approved unseen independent sources. P11, EXT6, O1, PAPER11, "
                       "prior confirmation sets and EDB/PSM/CONFIRM are exposed or reserved.")


_old = cohorts.old.legacy_module("real")
rows = _old.rows
truth = _old.truth
