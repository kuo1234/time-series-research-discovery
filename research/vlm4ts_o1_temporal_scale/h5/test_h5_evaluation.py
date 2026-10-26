"""Metric plumbing tests: fixed count identities only, no synthetic event labels."""
import pathlib
import unittest
from unittest import mock
import numpy as np
import h5_evaluation as ev

class EvaluationTests(unittest.TestCase):
    def test_pooled_f1_uses_summed_counts_and_coverage_denominators(self):
        records = [self.record(2, 1, 3), self.record(1, 2, 1)]
        result = ev.summarize_arm(records)
        q = result['fixed_threshold_alerts']['ewma_0.01']
        self.assertEqual((q['tp'], q['fp'], q['fn']), (3, 3, 4))
        self.assertAlmostEqual(q['f1_pooled'], 6/13)
        self.assertEqual(result['raw_full_ap_macro'], .4)
        self.assertEqual(q['total_time_points'], 20)

    def test_required_controls_missing_fail_closed(self):
        per = {s:{'arms':{'B': self.record(1,0,1)}} for s in ev.SERIES}
        with self.assertRaisesRegex(ValueError, 'controls'):
            ev.aggregate(per)

    def test_envelope_and_leave_ts5_are_independent_and_all_guards_apply(self):
        per = {}
        for series in ev.SERIES:
            arms = {name:self.record(2,1,2) for name in ev.REQUIRED_ARMS}
            arms['B'] = self.record(4,1,0)
            per[series] = {'arms':arms, 'coverage':{'event_count':4,'anchor_events_observed':4,'s10_events_observed':4}}
        result = ev.aggregate(per)
        self.assertEqual(result['leave_TS5_out']['series_count'],4)
        self.assertTrue(result['gate']['benefit_pass'])
        self.assertTrue(result['gate']['coverage_pass'])
        per[ev.SERIES[0]]['coverage']['anchor_events_observed']=2
        self.assertFalse(ev.aggregate(per)['gate']['coverage_pass'])

    def test_mask_metrics_uses_canonical_components_not_channel_sum(self):
        mask=np.array([False,True,True,False,True],dtype=bool)
        fake=mock.Mock()
        fake.contextual_confusion_matrix.return_value=(0,2,3,4)
        # No label array invented: overlap helper is replaced by fixed count identity.
        with mock.patch.object(ev.h4,'_event_overlap_metrics',return_value={'event_interval_coverage':.5,'event_count':7}), mock.patch.object(ev.h4,'intervals_from_mask',return_value=[(1,2),(4,4)]) as parts:
            r=ev.mask_metrics(mask, object(), object(), fake)
        parts.assert_called_once()
        self.assertEqual((r['tp'],r['fp'],r['fn']),(4,2,3))
        self.assertEqual(r['predicted_interval_count'],2)
        self.assertEqual(r['alert_point_count'],3)

    def test_all_five_evaluation_exports_metrics_without_runtime_score_arrays(self):
        import tempfile, types, sys, json
        from contextlib import ExitStack
        scored={}
        labels={}
        for series in ev.SERIES:
            alerts={"ewma_0.01":np.zeros(10,dtype=bool)}
            scored[series]={"T":10,"arms":{name:{"alerts":alerts} for name in ev.REQUIRED_ARMS},
                            "coverage_masks":{"B":np.ones(10,dtype=bool),"B_ANCHOR_ELIGIBLE":np.zeros(10,dtype=bool),"B_ADMITTED":np.zeros(10,dtype=bool),"S10":np.ones(10,dtype=bool)},"policies":{"B":{"paid_views":list(range(10))}}}
            labels[series]={"T":10,"labels":object(),"intervals":[],"series_source_sha256":"mock","selected_event_text_sha256":"mock"}
        fake_context=types.ModuleType("orion.evaluation.contextual")
        fake_eval=types.ModuleType("orion.evaluation");fake_eval.contextual=fake_context
        fake_orion=types.ModuleType("orion");fake_orion.evaluation=fake_eval
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as patches:
            patches.enter_context(mock.patch.dict(sys.modules,{"orion":fake_orion,"orion.evaluation":fake_eval,"orion.evaluation.contextual":fake_context}))
            patches.enter_context(mock.patch.object(ev,"_metric_arm",side_effect=lambda *args:self.record(2,1,2)))
            patches.enter_context(mock.patch.object(ev,"mask_metrics",return_value={"tp":2,"fp":1,"fn":2}))
            coverage_mock=patches.enter_context(mock.patch.object(ev.h4,"_coverage_label_counts",return_value={"event_ids_written":False}))
            result=ev.evaluate_all(scored,labels,object(),pathlib.Path(tmp))
            saved=json.loads((pathlib.Path(tmp)/"h5_aggregate.json").read_text())
        self.assertEqual(result["labels_read"],5)
        self.assertEqual(result["new_encodes"],0)
        for args in coverage_mock.call_args_list:
            self.assertFalse(np.asarray(args.args[2]).any(), "q-only acquired geometry must not count as anchor-event coverage")
        self.assertEqual(set(saved["series"]),set(ev.SERIES))
        self.assertNotIn("alerts",saved["series"][ev.SERIES[0]]["arms"]["B"])
        self.assertTrue(saved["series"][ev.SERIES[0]]["channel_event_counts"]["ewma_0.01"]["counts_are_not_additive"])

    def test_raw_fine_u_metric_keeps_rejected_observed_evidence_in_denominator(self):
        class LabelCountDouble:
            shape=(3,)
            def __len__(self):return 3
            def __getitem__(self, key):return self
            def sum(self):return 1
        arm={"raw":np.array([.1,.2,.3]),"post":np.array([.2,.2,.3]),
             "fine":np.array([np.nan,np.nan,.3]),"observed_mask":np.array([False,False,True]),
             "raw_fine":np.array([.1,.2,.3]),"raw_observed_mask":np.array([True,True,True]),"alerts":{}}
        with mock.patch.object(ev.h4,"_average_precision",return_value=.4):
            out=ev._metric_arm(arm,LabelCountDouble(),[],object())
        self.assertEqual(out["fine_u_count"],3)
        self.assertEqual(out["admitted_fine_u_count"],1)
        self.assertEqual(out["fine_u_role"],"PRE_ADMISSION_ACQUIRED_SUPPORT")

    def test_verification_effect_does_not_count_stable_kept_evidence_as_rejected(self):
        vd={"proposed":np.array([True,True,True]),"retained":np.array([True,False,False]),
            "stable_single":np.array([False,True,False]),"rejected":np.array([False,False,True])}
        with mock.patch.object(ev,"mask_metrics",side_effect=lambda mask,*args:{"tp":0,"fp":int(mask.sum()),"fn":0}):
            result=ev.verification_metrics(vd,object(),object(),object())
        self.assertEqual(result["final_retained"]["fp"],2)
        self.assertEqual(result["fp_change"],-1)

    @staticmethod
    def record(tp,fp,fn):
        q={'tp':tp,'fp':fp,'fn':fn,'event_interval_coverage':.5,'event_detection_coverage':.5,'alert_point_count':3,'predicted_interval_count':2,'event_point_alert_count':1,'event_point_count':4}
        return {'T':10,'raw_full_ap':.4,'post_full_ap':.3,'fine_u_raw_ap':None,'fine_u_count':0,'fine_u_positive_count':0,'fixed_threshold_alerts':{'ewma_0.01':q}}
