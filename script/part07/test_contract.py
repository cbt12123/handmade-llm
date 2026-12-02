"""Regression: direction alone cannot validate a normalized embedding service."""
import unittest
import numpy as np
from common import compare,require_parity

class ContractTests(unittest.TestCase):
    def setUp(self):self.reference=np.eye(3,dtype=np.float32)
    def test_identity_passes(self):require_parity(compare(self.reference,self.reference))
    def test_scaled_vectors_fail_even_with_perfect_cosine(self):
        metric=compare(self.reference,self.reference*2)
        self.assertAlmostEqual(metric['min_cosine'],1)
        with self.assertRaises(ValueError):require_parity(metric)
    def test_wrong_direction_fails(self):
        with self.assertRaises(ValueError):require_parity(compare(self.reference,-self.reference))
    def test_nonfinite_output_fails(self):
        with self.assertRaises(ValueError):compare(self.reference,self.reference*np.nan)
    def test_wrong_dimension_fails(self):
        with self.assertRaises(ValueError):compare(self.reference,np.ones((3,2)))

if __name__=='__main__':unittest.main()
