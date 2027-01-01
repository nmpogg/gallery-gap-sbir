"""Small CPU checks for matched episodes, gradients and metrics."""
import unittest

import torch

from experiments.gap import Bank, auxiliary, stats
from gallery_gap import gallery_gap_loss
from src.eval import compute_retrieval_metrics_batched


class TestGap(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        bank = Bank.__new__(Bank)
        bank.device = 'cpu'
        bank.sk, bank.ph = torch.randn(2, 20*32, 16)
        bank.sy = bank.py = torch.arange(20).repeat_interleave(32)
        bank.prepare(list(range(20)))
        self.bank = bank

    def test_sampling(self):
        labels, episodes = self.bank.sample(16, halves=2)
        self.assertEqual(len(labels.unique()), 16)
        for x, y in zip(*episodes):
            self.assertFalse((x.flatten(1, -2)[:, :, None] == y.flatten(1, -2)[:, None]).all(-1).any())
        photos = torch.cat([torch.cat((ref, pos), 1) for _, ref, pos, _ in episodes], 1)
        self.assertTrue(all(len(row.unique(dim=0)) == 16 for row in photos))
        for _, ref, pos, _ in episodes:
            self.assertFalse((ref[:, :, None] == pos[:, None]).all(-1).any())

    def test_loss(self):
        _, (episode,) = self.bank.sample(5)
        episode[0].requires_grad_()
        expected = torch.stack([gallery_gap_loss(*row) for row in zip(*episode)]).mean()
        actual = auxiliary(stats(episode, .02), 'excess', .01)
        torch.testing.assert_close(actual, expected)
        gradients = [torch.autograd.grad(loss, episode[0])[0] for loss in (expected, actual)]
        torch.testing.assert_close(*gradients)

    def test_ap(self):
        bank = self.bank
        result = compute_retrieval_metrics_batched(bank.sk, bank.ph, bank.sy, bank.py,
                                                   map_k=200, return_per_query=True)
        torch.testing.assert_close(result['ap'].mean(), result['mAP'])


if __name__ == '__main__':
    unittest.main()
