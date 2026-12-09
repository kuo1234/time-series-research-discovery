from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from edb_owner_authorization import (
    EDBPreparationBlocked,
    require_owner_authorization,
)


class OwnerAuthorizationGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="edb-auth-synthetic-")
        self.metadata = Path(self.temp.name) / "metadata"
        self.metadata.mkdir()
        self.value = {
            "schema_version": "EDB_OWNER_AUTHORIZATION_V1",
            "authorization_status": "CONFIRMED",
            "source": "synthetic",
            "authorization_version": "synthetic",
            "research_purpose": "synthetic test",
            "release_scope": "AGGREGATE_METRICS_AND_GROUP_LEVEL_DIFFERENCES",
            "owner_name": "synthetic",
            "owner_confirmed_at_utc": "2026-01-01",
            "owner_attestation": "synthetic",
            "citation": "synthetic",
            "no_redistribution": True,
            "p5_development_gate": "PENDING",
        }
        self.path = self.metadata / "owner_authorization_v1.json"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_pending_p5_gate_blocks_edb_preparation(self) -> None:
        self.path.write_text(json.dumps(self.value), encoding="utf-8")
        with self.assertRaises(EDBPreparationBlocked):
            require_owner_authorization(self.metadata)

    def test_pending_p5_gate_allows_e1_metadata_audit(self) -> None:
        self.path.write_text(json.dumps(self.value), encoding="utf-8")
        self.assertEqual(
            require_owner_authorization(
                self.metadata,
                require_p5_gate=False,
            )["p5_development_gate"],
            "PENDING",
        )

    def test_confirmed_owner_and_passing_p5_gate_allow_preparation(self) -> None:
        self.value["p5_development_gate"] = "PASS"
        self.path.write_text(json.dumps(self.value), encoding="utf-8")
        self.assertEqual(
            require_owner_authorization(self.metadata)["p5_development_gate"],
            "PASS",
        )


if __name__ == "__main__":
    unittest.main()
