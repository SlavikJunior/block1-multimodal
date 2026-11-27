from __future__ import annotations

import pytest

from block1.models import ModelRegistry


@pytest.mark.slow
def test_real_sentiment():
    result = ModelRegistry().sentiment("Это было ужасно")
    assert result["label"] in {"positive", "negative", "neutral"}
    assert 0 <= result["score"] <= 1
