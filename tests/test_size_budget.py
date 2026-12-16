import unittest
from runs.size_budget_campaign import horizons, BUDGET


class BudgetTests(unittest.TestCase):
    def test_all_allocations_within_strict_budget(self):
        for depth,fraction in [(10,.02),(14,.02),(12,.05),(12,.08),(12,.10)]:
            h=horizons(depth,fraction)
            self.assertEqual(h['width'],64*depth)
            self.assertLessEqual(h['total_flops'],BUDGET)
            step=h['flops_per_token']*524288
            self.assertLess(BUDGET-h['total_flops'],2*step)
            self.assertAlmostEqual(h['actual_sft_fraction'],fraction,delta=.001)
    def test_size_changes_affordable_tokens(self):
        small=horizons(10,.02);large=horizons(14,.02)
        self.assertGreater(small['pretrain_steps'],large['pretrain_steps'])
        self.assertLess(small['flops_per_token'],large['flops_per_token'])


if __name__=='__main__':unittest.main()
