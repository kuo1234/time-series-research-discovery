"""Synthetic zero-GT unit tests for the Issue #46 edit matcher and policies (python -m unittest test_i46_matching)."""
import itertools, pathlib, random, sys, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import i46_attr as A

def V(*ivs, conf=None):
    return [(f"V{k}", tuple(x), (conf[k] if conf else 3)) for k, x in enumerate(ivs)]
def types(S, Vs): return sorted(c["type"] for c in A.match(S, Vs))

class TestMatch(unittest.TestCase):
    def test_keep(self): self.assertEqual(types([(10, 20)], V((10, 20))), ["KEEP"])
    def test_small_shift_is_boundary(self):
        c = A.match([(10, 20)], V((12, 25)))
        self.assertEqual([x["type"] for x in c], ["BOUNDARY_EDIT"])
        self.assertEqual((c[0]["d_start"], c[0]["d_end"], c[0]["len_s"], c[0]["len_v"]), (2, 5, 11, 14))
        self.assertAlmostEqual(c[0]["iou_sv"], 9 / 16)
    def test_disjoint_is_delete_plus_add(self): self.assertEqual(types([(10, 20)], V((40, 50))), ["ADD", "DELETE"])
    def test_touching_not_overlapping(self): self.assertEqual(types([(10, 20)], V((21, 30))), ["ADD", "DELETE"])
    def test_single_point_overlap(self): self.assertEqual(types([(10, 20)], V((20, 30))), ["BOUNDARY_EDIT"])
    def test_empty_candidates_add(self): self.assertEqual(types([], V((5, 6))), ["ADD"])
    def test_empty_vlm_list_deletes_all(self): self.assertEqual(types([(1, 2), (5, 9)], []), ["DELETE", "DELETE"])
    def test_both_empty(self): self.assertEqual(A.match([], []), [])
    def test_duplicate_is_complex(self):
        c = A.match([(10, 20)], V((10, 20), (10, 20)))
        self.assertEqual([(x["type"], x["subtype"]) for x in c], [("COMPLEX", "DUPLICATE")])
        c = A.match([], V((3, 4), (3, 4)))
        self.assertEqual([(x["type"], x["subtype"]) for x in c], [("COMPLEX", "DUPLICATE")])
    def test_split(self):
        c = A.match([(10, 40)], V((10, 20), (30, 40)))
        self.assertEqual([(x["type"], x["subtype"]) for x in c], [("SPLIT", "1->2")])
    def test_merge(self):
        c = A.match([(10, 20), (30, 40)], V((10, 40)))
        self.assertEqual([(x["type"], x["subtype"]) for x in c], [("MERGE", "2->1")])
    def test_many_to_many_chain(self):
        c = A.match([(0, 10), (20, 30)], V((5, 22), (25, 40)))
        self.assertEqual([(x["type"], x["subtype"]) for x in c], [("COMPLEX", "2->2")])
    def test_nested_vlm_inside_keep_is_split(self):   # S=[10,20], V=[10,20] and [15,18] -> ambiguous 1->2
        self.assertEqual(types([(10, 20)], V((10, 20), (15, 18))), ["SPLIT"])
    def test_order_insensitive(self):
        S = [(0, 10), (20, 30), (50, 60), (80, 90)]; Vs = [(0, 10), (22, 35), (100, 110), (79, 81), (85, 95), (40, 45)]
        ref = [(c["type"], c["s_iv"], c["v_iv"]) for c in A.match(S, V(*Vs))]
        rng = random.Random(0)
        for _ in range(50):
            s2, v2 = S[:], Vs[:]; rng.shuffle(s2); rng.shuffle(v2)
            got = [(c["type"], c["s_iv"], c["v_iv"]) for c in A.match(s2, V(*v2))]
            self.assertEqual(got, ref)
    def test_tie_same_start_two_vlm(self):          # tie on start; deterministic ordering inside component
        c = A.match([(10, 20)], V((10, 15), (10, 12)))
        self.assertEqual(c[0]["v_iv"], [[10, 12], [10, 15]])

class TestCleaning(unittest.TestCase):
    def test_clip_out_of_range_swapped_badtype(self):
        res = {"interval_index": [[-5, 3], [5, 2], [200, 300], ["a", 4], [90, 120], [7, 7]], "confidence": [1, 2, 3, 1, 2, 3], "abnormal_description": ""}
        Vc, fl, ok = A.clean_intervals(res, "VALID", 100)
        self.assertEqual([p for _, p, _ in Vc], [(0, 3), (90, 99), (7, 7)])
        self.assertEqual([c for _, _, c in Vc], [1, 2, 3])
        self.assertEqual((fl["n_clipped"], fl["n_swapped"], fl["n_out_of_range"], fl["n_bad_type"]), (2, 1, 1, 1))

class TestPolicies(unittest.TestCase):
    S = [(0, 10), (20, 30), (50, 60), (80, 90)]
    Vs = V((0, 10), (22, 35), (100, 110), (79, 81), (85, 95), conf=[3, 2, 1, 2, 3])   # KEEP, BOUNDARY, ADD, SPLIT(80-90), DELETE(50-60)
    def P(self, rc="D_SCHEMA_VALID"):
        comps = A.match(self.S, self.Vs) if rc == "D_SCHEMA_VALID" else []
        return A.policies_for(self.S, rc, self.Vs, True, comps)
    def test_types(self): self.assertEqual(types(self.S, self.Vs), ["ADD", "BOUNDARY_EDIT", "DELETE", "KEEP", "SPLIT"])
    def test_delete_only(self): self.assertEqual(self.P()["DELETE_ONLY"], [[0, 10], [20, 30], [80, 90]])
    def test_add_only(self): self.assertEqual(self.P()["ADD_ONLY"], [[0, 10], [20, 30], [50, 60], [80, 90], [100, 110]])
    def test_boundary_only(self): self.assertEqual(self.P()["BOUNDARY_ONLY"], [[0, 10], [22, 35], [50, 60], [80, 90]])
    def test_split_untouched_by_type_policies(self):
        for t in ("DELETE_ONLY", "ADD_ONLY", "BOUNDARY_ONLY"): self.assertIn([80, 90], self.P()[t])
    def test_conf_strict(self): self.assertNotIn([100, 110], self.P()["FULL_PAPER_CONF_STRICT"])
    def test_failure_falls_back(self):
        for rc in ("A_TRANSPORT_OR_HTTP_ERROR", "B_HTTP200_UNPARSEABLE", "C_PARSED_SCHEMA_INVALID"):
            p = A.policies_for(self.S, rc, [], False, [])
            for t in ("SAFE_FALLBACK_RAW", "SAFE_FALLBACK_CONF", "DELETE_ONLY", "ADD_ONLY", "BOUNDARY_ONLY"):
                self.assertEqual(p[t], [list(x) for x in self.S], (rc, t))
            self.assertEqual(p["FULL_RAW"], [])            # #45 upstream rule: error -> empty (kept as the comparison arm)
    def test_valid_empty_list_is_real_delete(self):
        p = A.policies_for(self.S, "D_SCHEMA_VALID", [], True, A.match(self.S, []))
        self.assertEqual(p["DELETE_ONLY"], []); self.assertEqual(p["SAFE_FALLBACK_RAW"], [])
    def test_safe_raw_equals_full_raw_when_valid(self): self.assertEqual(self.P()["SAFE_FALLBACK_RAW"], self.P()["FULL_RAW"])

class TestNoGT(unittest.TestCase):
    def test_matcher_has_no_label_arguments(self):
        import inspect
        for f in (A.match, A.apply_policy, A.policies_for, A.clean_intervals, A.response_class):
            for p in inspect.signature(f).parameters: self.assertNotIn(p.lower(), ("iv", "gt", "labels", "events", "truth"))

class TestScoreHelpers(unittest.TestCase):
    def test_multi_pred_same_event(self):   # recall bookkeeping: 2 predictions hitting one event count one event hit
        hit = [any(A.ov(e, p) for p in [(1, 3), (2, 5)]) for e in [(2, 2)]]
        self.assertEqual(sum(hit), 1)

if __name__ == "__main__": unittest.main()
