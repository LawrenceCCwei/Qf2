import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from inputs import rolling_threshold, sb
from risk import Scenarios,es_loss


class RiskTests(unittest.TestCase):
    def setUp(self):
        a=np.tile([-1.,1.],200)
        self.x=np.column_stack([a,-.8*a,a*.2])
        self.d=dict(dollar_changes=self.x,cov=np.tile(np.eye(3),(400,1,1)))
        self.s=Scenarios(self.d)

    def test_tail(self):
        self.assertAlmostEqual(es_loss(np.arange(1,24)),(23+.15*22)/1.15)
        self.assertAlmostEqual(es_loss(np.arange(1,41)),39.5)
        a=np.random.default_rng(25).normal(size=731)
        self.assertAlmostEqual(es_loss(a),sb.empirical_es95_pct(-a)/100)

    def test_reversal_flat_short(self):
        for sign in (1,-1):
            for h in (0,-2*sign):
                row=self.s.assess(251,[h,0,0],0,sign,1)
                self.assertTrue(row['flat'])
                self.assertEqual(row['delta'],1)
                self.assertEqual(row['extra'],1)

    def test_hedge_multilot(self):
        row=self.s.assess(251,[1,0,0],1,1,3)
        self.assertAlmostEqual(row['delta'],-.8)
        self.assertAlmostEqual(row['full_delta'],.4)
        self.assertTrue(row['flipped'])

    def test_missing_and_cutoff(self):
        self.x[0,2]=np.nan
        self.assertTrue(np.isnan(self.s.risk(179,np.ones(3))))
        self.assertTrue(np.isfinite(self.s.risk(180,np.ones(3))))
        self.x[252:,:]=9999
        self.assertEqual(len(self.s.window(251)),251)
        self.assertEqual(self.s.risk(251,np.array([1,0,0])),1)

    def test_expiry(self):
        self.x[0]=[-100,0,0]
        self.assertGreater(self.s.risk(251,np.array([1,0,0])),1)
        self.assertEqual(self.s.risk(252,np.array([1,0,0])),1)

    def test_rolling(self):
        p=pd.Series(np.arange(600,dtype=float))
        part=pd.Series(['train']*80+['match']*252+['test']*268)
        a,w=rolling_threshold(p,part,252)
        self.assertEqual(a[80],p.iloc[:80].quantile(.8))
        self.assertEqual(a[332],p.iloc[80:332].quantile(.8))
        self.assertFalse(w[332])
        p.iloc[332:]=0
        b,_=rolling_threshold(p,part,252)
        self.assertEqual(a[332],b[332])
        p.iloc[332:]=np.nan
        b,w=rolling_threshold(p,part,252)
        self.assertTrue(w[599])
        self.assertEqual(b[599],p.iloc[80:332].quantile(.8))

    def test_gate(self):
        np.testing.assert_array_equal(sb.gated_position(np.array([-1,1,1,-1]),
            np.array([3,3,1,2]),np.array([1,1,3,0]),np.array([0,0,0,1],bool)),[0,1,1,-2])
