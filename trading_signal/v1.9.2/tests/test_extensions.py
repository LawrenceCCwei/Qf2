import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from postcap import paired_delta
from nested import GROUPS
from inputs import MARKETS,SEED
from risk import es_loss


class ExtensionTests(unittest.TestCase):
    def test_pairing(self):
        x=np.arange(243,dtype=float)**2
        for block in (5,20):
            d=paired_delta(x,x+7,block,np.random.default_rng(SEED),251)
            np.testing.assert_allclose(d,7,atol=1e-9)

    def test_fractional_block(self):
        x=np.random.default_rng(55).normal(size=241)
        y=np.roll(x,1)+.5*x
        # A block of exactly n is a circular rotation. ES is invariant.
        d=paired_delta(x,y,len(x),np.random.default_rng(SEED),15)
        np.testing.assert_allclose(d,es_loss(y)-es_loss(x),atol=1e-12)

    def test_nested(self):
        for cols in GROUPS.values():
            self.assertTrue({*MARKETS,'vol20'}.issubset(cols))
            self.assertEqual(len(set(cols)),len(cols))
        self.assertEqual(len(GROUPS['Vall']),22)
        self.assertEqual(len(GROUPS['Vstate']),8)
