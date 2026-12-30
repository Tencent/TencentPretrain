from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from finetune.run_cmrc import evaluate


@pytest.mark.parametrize("peak", [3, 4, 5])
def test_only_context_character_is_an_inclusive_answer(peak):
    # [CLS], question, [SEP], answer, [SEP], padding
    sample = ([1, 2, 3, 4, 3, 0], [1, 1, 1, 2, 2, 0], 3, 3, ["京"], "q", 1, 0, 0)
    examples = [("京", "哪", "q", [0], [0], ["京"])]
    logits = torch.zeros(1, 6)
    logits[0, peak] = 10
    model = Mock(return_value=(None, logits, logits))
    args = SimpleNamespace(batch_size=1, device="cpu", model=model, logger=Mock())
    assert evaluate(args, [sample], examples) == 100.0


def test_special_tokens_cannot_win_over_a_two_character_span():
    sample = ([1, 2, 3, 4, 5, 3, 0], [1, 1, 1, 2, 2, 2, 0], 3, 4, ["北京"], "q", 1, 0, 0)
    examples = [("北京", "哪", "q", [0], [1], ["北京"])]
    starts = torch.tensor([[0., 0., 0., 5., 1., 10., 0.]])
    ends = torch.tensor([[0., 0., 0., 1., 5., 0., 10.]])
    model = Mock(return_value=(None, starts, ends))
    args = SimpleNamespace(batch_size=1, device="cpu", model=model, logger=Mock())
    assert evaluate(args, [sample], examples) == 100.0


def test_no_context_tokens_does_not_select_separator():
    sample = ([1, 2, 3, 3], [1, 1, 1, 2], 0, 0, ["京"], "q", 1, 0, 0)
    logits = torch.zeros(1, 4)
    args = SimpleNamespace(batch_size=1, device="cpu", model=Mock(return_value=(None, logits, logits)), logger=Mock())
    assert evaluate(args, [sample], [(" ", "哪", "q", [0], [0], ["京"])]) == 0.0
