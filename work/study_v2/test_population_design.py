import unittest
from dataclasses import replace
from collections import Counter
import numpy as np
from population import draw_population,graph_seed,stream_key
from design import Design,EXPECTED
from runner import DataFactory,parameters,execute

class PopulationChecks(unittest.TestCase):
    def test_prior_change_does_not_shift_other_traits_or_seeds(self):
        a=draw_population(1000,'verification',0,0)
        b=draw_population(1000,'verification',0,0,prior_shape=(4.,2.))
        self.assertFalse(np.array_equal(a.prior,b.prior))
        for key in ('dread','threshold','identity','congruence','seeds'):
            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
    def test_label_shuffle_and_identity_change_preserve_other_traits(self):
        a=draw_population(1000,'verification',0,0)
        b=draw_population(1000,'verification',0,0,alignment=False,identity_strength=.8)
        for key in ('prior','dread','threshold','seeds'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        self.assertEqual(np.count_nonzero(b.congruence==1),500)
        self.assertFalse(np.array_equal(a.congruence,b.congruence))
    def test_balanced_seeds_are_paired_subsets(self):
        a=draw_population(1000,'verification',0,0,seed_mode='A')
        b=draw_population(1000,'verification',0,0,seed_mode='B')
        c=draw_population(1000,'verification',0,0,seed_mode='balanced')
        np.testing.assert_array_equal(c.seeds[:5],a.seeds[:5]);np.testing.assert_array_equal(c.seeds[5:],b.seeds[:5])
        np.testing.assert_array_equal(a.prior,b.prior)
    def test_pilot_main_families_distinct(self):
        a=draw_population(1000,'pilot',0,0);b=draw_population(1000,'main',0,0)
        self.assertFalse(np.array_equal(a.prior,b.prior))
        self.assertNotEqual(graph_seed('pilot',1000,12,.15,0).entropy,graph_seed('main',1000,12,.15,0).entropy)
    def test_invalid_stream_inputs_rejected(self):
        with self.assertRaises(ValueError):stream_key('pilot','prior',1000,-1)
        with self.assertRaises(ValueError):stream_key('pilot','prior',1000,0,.5)

class DesignChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.design=Design()
    def test_exact_protocol_inventory(self):
        self.assertEqual(len(self.design.scenarios),1520)
        self.assertEqual(self.design.execution_count(),62560)
        self.assertEqual(self.design.execution_count(2,2),6080)
        self.assertEqual(Counter(s.module for s in self.design.scenarios),Counter({k:v[0] for k,v in EXPECTED.items()}))
    def test_all_baselines_and_references_are_resolved(self):
        for s in self.design.scenarios:
            self.assertIn(s.baseline_id,self.design.by_id)
            if s.reference_id:self.assertIn(s.reference_id,self.design.by_id)
            self.assertEqual(self.design.by_id[s.baseline_id].threat,0)
        for a in self.design.aliases:self.assertIn(a['source_id'],self.design.by_id)
    def test_degree_control_reuses_low_mixing_main_graph(self):
        group=[s for s in self.design.scenarios if s.module=='M6']
        self.assertEqual({s.mu for s in group},{.15,.5})
        aliases=[a for a in self.design.aliases if a['module']=='M6']
        for a in aliases:
            source=self.design.by_id[a['source_id']]
            # Only the unchanged 0.02 graph may alias a physical M1 run.
            if source.module=='M1':self.assertEqual(source.mu,.02)
    def test_fixed_w_control_matches_reference_coefficients(self):
        for s in self.design.scenarios:
            if s.module=='M4':
                p=parameters(s);r=parameters(self.design.by_id[s.reference_id])
                self.assertEqual(p.belief_share*p.norm_weight+p.expressive_norm,
                                 r.belief_share*r.norm_weight+r.expressive_norm)
    def test_factory_pairs_actors_across_mixing(self):
        a=self.design.by_id[self.design.main(.02,.2,0,0,'neither')]
        b=self.design.by_id[self.design.main(.5,.8,2.5,1,'both')]
        f=DataFactory('verification')
        self.assertIs(f.population(a,0,0),f.population(b,0,0))
        self.assertFalse(np.array_equal(np.concatenate(f.graph(a,0)),np.concatenate(f.graph(b,0))))

if __name__=='__main__':unittest.main(verbosity=2)
