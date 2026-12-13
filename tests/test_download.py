"""Check dataset downloader validation without contacting an external service."""

from pathlib import Path

import pandas as pd
import pytest

from download_data import validate
from src.data import COLUMNS


def test_rejects_wrong_size(tmp_path):
    file = tmp_path / 'train.csv'
    pd.DataFrame({**{c: [1, 2] for c in COLUMNS}, 'ACTION': [1, 0]}).to_csv(file, index=False)
    with pytest.raises(ValueError, match='Unexpected shape'):
        validate(file)


def test_rejects_missing_action(tmp_path):
    file = tmp_path / 'train.csv'
    pd.DataFrame({c: [1] for c in COLUMNS}).to_csv(file, index=False)
    with pytest.raises(ValueError, match='columns'):
        validate(file)


def test_accepts_valid_statistics(tmp_path):
    file = tmp_path / 'train.csv'
    labels = [1] * 30872 + [0] * 1897
    pd.DataFrame({**{c: range(len(labels)) for c in COLUMNS},
                  'ACTION': labels}).to_csv(file, index=False)
    df = validate(file)
    assert len(df) == 32769
    assert (df.ACTION == 0).sum() == 1897
