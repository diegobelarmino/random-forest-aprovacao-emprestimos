from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from emprestimo.dados import ALVO, carregar

RAIZ = Path(__file__).resolve().parents[1]
CSV = RAIZ / "data" / "raw" / "credit_approval.csv"


@pytest.fixture(scope="session")
def base() -> pd.DataFrame:
    return carregar(CSV)


@pytest.fixture(scope="session")
def base_pequena(base: pd.DataFrame) -> pd.DataFrame:
    amostra, _ = train_test_split(base, train_size=2400, random_state=7, stratify=base[ALVO])
    return amostra.sort_index().reset_index(drop=True)
