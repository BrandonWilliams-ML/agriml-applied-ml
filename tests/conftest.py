import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def base_data():
    rng = np.random.default_rng(7)
    n = 600
    return pd.DataFrame({
        "N": rng.uniform(0, 140, n),
        "P": rng.uniform(5, 145, n),
        "K": rng.uniform(5, 205, n),
        "temperature": rng.uniform(8, 42, n),
        "humidity": rng.uniform(10, 100, n),
        "ph": rng.uniform(3.5, 9.5, n),
        "rainfall": rng.uniform(20, 300, n),
        "label": rng.choice(["rice", "maize", "cotton"], n),
    })
