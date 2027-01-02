# NIGHT09 event scoring

`events.score(y, boxes, reference, current)` returns Python integer counts for one series. Labels are binary and 1D. Original boxes are integer `[M,2]` intervals `0 <= start < stop <= len(y)`; overlaps are allowed. Both center lists contain unique zero-based in-range integers and may differ in size or be empty. Empty labels require empty inputs. Invalid inputs raise `ValueError`.

An event is a maximal contiguous positive run. Only centers claim events. For `current`, `sent` counts centers, `normal` counts normal centers, `repeat` counts additional hits on the same event, and `extension` counts distinct hit events intersecting any original box. `short` (1–60 points), `single` (one, included in short), and `long` (61+) count distinct hit events entirely outside all boxes. Hence `sent = normal + repeat + extension + short + long`.

For each size class, `lost_` counts reference-only IDs and `gain_` current-only IDs, not net changes. Prefix any of these three forms with `all_` to include box-touched events. In each scope and class, current + lost = reference + gain.

`normal5` sums normal points over each current center’s clipped ±2 window, counting overlaps per review. `empty` counts windows containing only normals. Windows never affect event credit. Time and space are linear in series and input sizes. Run `python test_events.py` for boundary, validation and randomized brute-force checks.
