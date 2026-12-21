import unittest
import numpy as np
from analyze_confirmation import paired_bootstrap

class StudentizationChecks(unittest.TestCase):
    def test_reproducible_paired_maximum(self):
        x=np.arange(20,dtype=float).reshape(10,2)/20
        a=paired_bootstrap(x,[1,2],200);b=paired_bootstrap(x,[1,2],200)
        self.assertEqual(a[3],b[3]);self.assertEqual(a[4],b[4])
        np.testing.assert_array_equal(a[0],b[0])
    def test_zero_original_variance_is_not_estimable(self):
        x=np.ones((10,2));a=paired_bootstrap(x,[2],20)
        self.assertFalse(a[2].any());self.assertEqual(a[3],{'fixed_SE':0.,'studentized':0.})
    def test_zero_resample_se_is_not_silently_dropped(self):
        x=np.array([[0.],[0.],[0.],[1.]])
        a=paired_bootstrap(x,[3],1000)
        self.assertTrue(np.isinf(a[3]['studentized']))
        self.assertGreater(a[4]['infinite_replicates'],50)
    def test_perfectly_opposite_contrasts_have_identical_maximum(self):
        x=np.linspace(-2,2,30)[:,None]
        a=paired_bootstrap(x,[5],1000);b=paired_bootstrap(np.c_[x,-x],[5],1000)
        self.assertAlmostEqual(a[3]['fixed_SE'],b[3]['fixed_SE'],places=12)
        self.assertAlmostEqual(a[3]['studentized'],b[3]['studentized'],places=12)

if __name__=='__main__':unittest.main(verbosity=2)
