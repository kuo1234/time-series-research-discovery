import unittest
import numpy as np
from tools.swat_p2_vision import render_pair,score_joint


class FrozenRules(unittest.TestCase):
    def test_independent_lit_image_matches_joint_lower_panel(self):
        values=np.column_stack([np.sin(np.arange(224)),np.cos(np.arange(224))])
        center=np.array([0.,0.]);half=np.array([2.,2.])
        joint=render_pair(values,center,half,layout='joint')
        single=render_pair(values,center,half,layout='independent_half',channel=1)
        self.assertEqual(joint.crop((0,112,224,224)).tobytes(),single.crop((0,112,224,224)).tobytes())
        self.assertEqual(set(single.crop((0,0,224,112)).tobytes()),{255})
    def test_tuple_distance_has_exact_frozen_scale(self):
        x=np.array([1.,0.]);y=np.array([0.,1.])
        self.assertAlmostEqual(score_joint((x,x),[(y,y)]),1.)

if __name__=='__main__':unittest.main()
