import numpy as np
import pandas as pd
import pytest

from tests.conftest import smart_assert_equal


@pytest.mark.parametrize("make", [pd.Series, pd.DataFrame])
def test_pandas_values_in_nested_results(make):
    result = {"values": make([1.0, np.nan])}
    smart_assert_equal(result, {"values": make([1.0, np.nan])})
    with pytest.raises(AssertionError, match="values"):
        smart_assert_equal(result, {"values": make([2.0, np.nan])})


@pytest.mark.parametrize("actual, expected", [([1], [1, 2]), ([1, 2], [1]), ({}, {"a": None}), ({"a": None}, {})])
def test_nested_result_shape(actual, expected):
    with pytest.raises(AssertionError, match="values"):
        smart_assert_equal({"values": actual}, {"values": expected})
