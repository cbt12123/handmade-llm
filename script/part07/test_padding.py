import unittest
import numpy as np
from padding import plan_batches, restore_vectors


class PaddingTests(unittest.TestCase):
    def test_bucket_edges_and_input_order(self):
        lengths = [129, 1, 32, 33, 128, 512]
        mask = np.array([[1] * n + [0] * (512-n) for n in lengths])
        feed = {'attention_mask': mask, 'input_ids': mask * 7, 'token_type_ids': mask * 0}
        jobs = plan_batches(feed, 'buckets')
        self.assertEqual([(ids, x['input_ids'].shape) for ids, x in jobs],
                         [([1, 2], (2, 32)), ([3, 4], (2, 128)), ([0, 5], (2, 512))])
        for ids, x in jobs:
            self.assertEqual(x['attention_mask'].sum(), sum(lengths[i] for i in ids))
        result = restore_vectors([(ids, np.array([[i, i+1] for i in ids])) for ids, _ in jobs], 6)
        np.testing.assert_array_equal(result, [[i, i+1] for i in range(6)])

    def test_fixed_policy_is_an_actual_unbucketed_control(self):
        feed = {'attention_mask': np.ones((3, 512)), 'input_ids': np.ones((3, 512)),
                'token_type_ids': np.zeros((3, 512))}
        jobs = plan_batches(feed, 'fixed512')
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0][0], [0, 1, 2])
        self.assertEqual(jobs[0][1]['input_ids'].shape, (3, 512))


if __name__ == '__main__':
    unittest.main()
