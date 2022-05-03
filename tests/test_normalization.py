import unittest

import numpy
from pandas import DataFrame, Series

from stat_utils import normalization


class NormalizationTest(unittest.TestCase):
    def test_series_box_cox(self):
        rng = numpy.random.default_rng(seed=42)
        series = Series(rng.poisson(10, 1000))
        normalization.normalize_series(series, method="box-cox")

        series = Series(rng.poisson(2, 1000))
        try:
            normalization.normalize_series(series, method="box-cox")
            self.fail("ValueError expected")
        except:
            pass

        normalization.normalize_series(series, method="yeo-johnson")

        normalization.quantile_transform_series(series, n_quantiles=10)

    def test_dframe(self):
        rng = numpy.random.default_rng(seed=42)
        series = Series(rng.poisson(10, 1000))
        dframe = DataFrame({1: series, 2: series})
        norm_dframe = normalization.normalize_dframe(dframe, method="box-cox")
        norm_series = norm_dframe[1]
        norm_series2 = normalization.normalize_series(series, method="box-cox")
        assert numpy.allclose(norm_series, norm_series2)

        normalization.normalize_dframe(dframe, method="yeo-johnson")
        normalization.quantile_transform_dframe(dframe, n_quantiles=10)


if __name__ == "__main__":
    unittest.main()
