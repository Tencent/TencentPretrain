import unittest

import torch

from tencentpretrain.utils.dataloader import utterance_cmvn


class UtteranceCmvnTest(unittest.TestCase):
    def test_low_variance_features(self):
        features = torch.tensor([[10.0, -12.0], [10.001, -12.002], [9.999, -11.998]])
        reference = features.double()
        expected = (reference - reference.mean(0)) / reference.std(0, unbiased=False)
        self.assertTrue(torch.allclose(utterance_cmvn(features), expected.float(), atol=1e-5))

    def test_normalization_options(self):
        features = torch.tensor([[1., 3.], [5., 7.]])
        self.assertTrue(torch.equal(utterance_cmvn(features, normalize_means=False),
                                    features / 2))
        self.assertTrue(torch.equal(utterance_cmvn(features, normalize_vars=False),
                                    features - features.mean(0)))

    def test_single_frame(self):
        features = torch.tensor([[1., 2.]])
        self.assertTrue(torch.equal(utterance_cmvn(features), torch.zeros_like(features)))
