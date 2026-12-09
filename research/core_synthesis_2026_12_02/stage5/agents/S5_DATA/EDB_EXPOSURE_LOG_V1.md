# EDB Exposure Log

| Time (UTC) | Source | Content summary | Owner adjudication |
|---|---|---|---|
| 2026-12-09T04:13:56Z | Search-result preview returned for a PhysioNet EDB citation-format query; snippet referenced the EDB dataset text file. The underlying document was not opened. | The preview displayed the database-wide aggregate “438,642 annotations”. It contained no record- or subject-level ST/T event count or location. The owner states this total is predominantly beat annotations and cannot affect method, roster, or decision criteria. | **Accepted** — whole-database aggregate; no record-level information; accepted by the model owner. |
| 2026-12-09T08:03:38Z | Custody-only E1-G raw-aux classification and pairing audit. | The primary model saw only the prior normalized signature list and the three requested aggregates: 87 ambiguous-excluded qualified records, 0 unpaired-excluded qualified records, and 2 remaining effective subject groups. It also received the boolean that no new normalized style was observed and the resulting `LABEL_CONTRACT_BLOCKED` status. No record IDs, event counts, positions, raw aux strings, point labels, or scores were exposed. | No separate adjudication; the preregistered E1-G fail-closed thresholds yield `LABEL_CONTRACT_BLOCKED`. |

The annotation files were parsed only inside the EDB custody boundary for the E1-G audit. The primary model received no record-level annotation data. This exposure log documents aggregate disclosure and does not itself create any additional record- or subject-level exclusion.
