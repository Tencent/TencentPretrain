from types import SimpleNamespace
from unittest.mock import patch

from tencentpretrain.utils.mask import CLS_TOKEN, PAD_TOKEN, SEP_TOKEN, create_index


def test_mask_spans_stop_at_special_tokens_and_resume_after_them():
    tokenizer = SimpleNamespace(vocab={PAD_TOKEN: 0, CLS_TOKEN: 1, SEP_TOKEN: 2})
    tokens = [1, 5, 2, 6, 7, 1, 8, 0, 9, 10, 11, 12]
    with patch("tencentpretrain.utils.mask.get_span_len", return_value=3):
        spans, source = create_index(tokens, tokenizer, False, True, 0.2, 3)
    assert source == tokens
    assert spans == [[1, 1], [3, 2], [6, 1], [8, 3], [11, 1]]
