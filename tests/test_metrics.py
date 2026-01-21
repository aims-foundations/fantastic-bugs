"""
Unit tests for src/metrics.py

Tests cover all metric calculation functions used for detecting
problematic items in AI benchmarks.
"""

import numpy as np
import pytest
from src.metrics import (
    scalability_coefs,
    calculate_tetrachoric,
    calculate_item_total_corr,
    calculate_prediction_variance,
    calculate_fleiss_kappa_score,
)


class TestScalabilityCoefs:
    """Tests for the scalability_coefs function."""

    def test_basic_output_structure(self):
        """Test that output contains all expected keys."""
        np.random.seed(42)
        X = np.random.randint(0, 2, (50, 5))
        result = scalability_coefs(X)

        assert 'Hi' in result
        assert 'Zi' in result
        assert 'H' in result
        assert 'Z' in result
        assert 'Hij' in result
        assert 'Zij' in result

    def test_output_shapes(self):
        """Test that outputs have correct shapes."""
        np.random.seed(42)
        n_subjects, n_items = 100, 10
        X = np.random.randint(0, 2, (n_subjects, n_items))
        result = scalability_coefs(X)

        assert result['Hi'].shape == (n_items,)
        assert result['Zi'].shape == (n_items,)
        assert isinstance(result['H'], (int, float, np.floating))
        assert isinstance(result['Z'], (int, float, np.floating))
        assert result['Hij'].shape == (n_items, n_items)
        assert result['Zij'].shape == (n_items, n_items)

    def test_diagonal_is_zero(self):
        """Test that diagonal of Hij and Zij matrices is zero."""
        np.random.seed(42)
        X = np.random.randint(0, 2, (50, 5))
        result = scalability_coefs(X)

        np.testing.assert_array_equal(np.diag(result['Hij']), np.zeros(5))
        np.testing.assert_array_equal(np.diag(result['Zij']), np.zeros(5))

    def test_input_validation_2d(self):
        """Test that 1D input raises ValueError."""
        X = np.array([1, 2, 3, 4, 5])
        with pytest.raises(ValueError, match="2D array"):
            scalability_coefs(X)

    def test_input_validation_min_items(self):
        """Test that single-item input raises ValueError."""
        X = np.array([[1], [0], [1], [0], [1]])
        with pytest.raises(ValueError, match="at least 2 items"):
            scalability_coefs(X)

    def test_input_validation_min_subjects(self):
        """Test that too few subjects raises ValueError."""
        X = np.array([[1, 0], [0, 1], [1, 1]])
        with pytest.raises(ValueError, match="at least 5 subjects"):
            scalability_coefs(X)

    def test_pandas_input(self):
        """Test that pandas DataFrame input works."""
        import pandas as pd
        np.random.seed(42)
        X = pd.DataFrame(np.random.randint(0, 2, (50, 5)))
        result = scalability_coefs(X)
        assert 'H' in result

    def test_perfect_scalability(self):
        """Test with perfectly scalable data (Guttman pattern)."""
        # Guttman pattern: items ordered by difficulty
        X = np.array([
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 0],
            [1, 1, 1, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ])
        result = scalability_coefs(X)
        # H should be high for Guttman patterns
        assert result['H'] > 0.5


class TestCalculateTetrachoric:
    """Tests for the calculate_tetrachoric function."""

    def test_output_shape(self):
        """Test that output has correct shape."""
        np.random.seed(42)
        data = np.random.randint(0, 2, (50, 5))
        result = calculate_tetrachoric(data, show_progress=False)
        assert result.shape == (5,)

    def test_values_in_range(self):
        """Test that correlations are in valid range [-1, 1]."""
        np.random.seed(42)
        data = np.random.randint(0, 2, (100, 10))
        result = calculate_tetrachoric(data, show_progress=False)
        assert np.all((result >= -1) | np.isnan(result))
        assert np.all((result <= 1) | np.isnan(result))

    def test_identical_items(self):
        """Test with identical items (perfect correlation)."""
        data = np.array([[1, 1], [0, 0], [1, 1], [0, 0], [1, 1]])
        result = calculate_tetrachoric(data, show_progress=False)
        # Identical items should have correlation of 1
        np.testing.assert_array_almost_equal(result, [1.0, 1.0])

    def test_binary_input(self):
        """Test that function handles binary (0/1) input."""
        np.random.seed(42)
        data = np.random.randint(0, 2, (30, 4))
        result = calculate_tetrachoric(data, show_progress=False)
        assert len(result) == 4


class TestCalculateItemTotalCorr:
    """Tests for the calculate_item_total_corr function."""

    def test_output_length(self):
        """Test that output has correct length."""
        np.random.seed(42)
        X = np.random.randint(0, 2, (50, 5))
        result = calculate_item_total_corr(X)
        assert len(result) == 5

    def test_returns_list(self):
        """Test that output is a list."""
        np.random.seed(42)
        X = np.random.randint(0, 2, (50, 5))
        result = calculate_item_total_corr(X)
        assert isinstance(result, list)

    def test_values_in_range(self):
        """Test that correlations are in valid range [-1, 1]."""
        np.random.seed(42)
        X = np.random.randint(0, 2, (100, 10))
        result = calculate_item_total_corr(X)
        for r in result:
            assert -1 <= r <= 1 or np.isnan(r)

    def test_perfect_correlation(self):
        """Test with items that perfectly predict total."""
        # All items are the same, so each correlates perfectly with total
        X = np.array([[1, 1, 1], [0, 0, 0], [1, 1, 1], [0, 0, 0], [1, 1, 1]])
        result = calculate_item_total_corr(X)
        for r in result:
            assert abs(r - 1.0) < 0.01

    def test_single_item(self):
        """Test with single item."""
        X = np.array([[1], [0], [1], [0], [1]])
        result = calculate_item_total_corr(X)
        assert len(result) == 1


class TestCalculatePredictionVariance:
    """Tests for the calculate_prediction_variance function."""

    def test_output_shape(self):
        """Test that output has correct shape."""
        np.random.seed(42)
        data = np.random.randint(0, 2, (50, 5))
        result = calculate_prediction_variance(data)
        assert result.shape == (5,)

    def test_non_negative(self):
        """Test that variances are non-negative."""
        np.random.seed(42)
        data = np.random.randint(0, 2, (100, 10))
        result = calculate_prediction_variance(data)
        assert np.all(result >= 0)

    def test_zero_variance(self):
        """Test with constant columns (zero variance)."""
        data = np.array([[1, 0], [1, 0], [1, 0], [1, 0], [1, 0]])
        result = calculate_prediction_variance(data)
        np.testing.assert_array_equal(result, [0, 0])

    def test_maximum_variance_binary(self):
        """Test that binary data has variance <= 0.25."""
        np.random.seed(42)
        data = np.random.randint(0, 2, (1000, 10))
        result = calculate_prediction_variance(data)
        # For binary data, max variance is 0.25 (at p=0.5)
        assert np.all(result <= 0.25 + 1e-10)

    def test_known_variance(self):
        """Test with known variance."""
        # Equal 0s and 1s gives variance of 0.25
        data = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
        result = calculate_prediction_variance(data)
        np.testing.assert_array_almost_equal(result, [0.25, 0.25])


class TestCalculateFleissKappaScore:
    """Tests for the calculate_fleiss_kappa_score function."""

    def test_returns_float(self):
        """Test that output is a float."""
        np.random.seed(42)
        data = np.random.randint(0, 2, (50, 5))
        result = calculate_fleiss_kappa_score(data)
        assert isinstance(result, (int, float, np.floating))

    def test_value_in_range(self):
        """Test that kappa is in valid range [-1, 1]."""
        np.random.seed(42)
        data = np.random.randint(0, 2, (100, 20))
        result = calculate_fleiss_kappa_score(data)
        assert -1 <= result <= 1

    def test_perfect_agreement(self):
        """Test with perfect agreement (all same responses)."""
        # All raters give same answer for each item
        data = np.array([[1, 0, 1], [1, 0, 1], [1, 0, 1], [1, 0, 1], [1, 0, 1]])
        result = calculate_fleiss_kappa_score(data)
        # Perfect agreement should give kappa close to 1
        # Note: statsmodels may return nan or 1 for degenerate cases
        assert result == 1.0 or np.isnan(result)

    def test_random_agreement(self):
        """Test with random data (kappa should be close to 0)."""
        np.random.seed(42)
        # Large random sample should have kappa close to 0
        data = np.random.randint(0, 2, (1000, 100))
        result = calculate_fleiss_kappa_score(data)
        # Random agreement gives kappa near 0 (within reasonable tolerance)
        assert abs(result) < 0.1


class TestIntegration:
    """Integration tests combining multiple metrics."""

    def test_all_metrics_run_on_same_data(self):
        """Test that all metrics can be computed on the same dataset."""
        np.random.seed(42)
        data = np.random.randint(0, 2, (100, 20))

        # All should run without error
        scalability = scalability_coefs(data)
        tetrachoric = calculate_tetrachoric(data, show_progress=False)
        item_total = calculate_item_total_corr(data)
        pred_var = calculate_prediction_variance(data)
        fleiss = calculate_fleiss_kappa_score(data)

        # Check outputs are valid
        assert scalability['H'] is not None
        assert len(tetrachoric) == 20
        assert len(item_total) == 20
        assert len(pred_var) == 20
        assert fleiss is not None

    def test_metrics_with_edge_case_data(self):
        """Test metrics with minimum valid data size."""
        np.random.seed(42)
        # Minimum: 5 subjects, 2 items
        data = np.random.randint(0, 2, (5, 2))

        scalability = scalability_coefs(data)
        tetrachoric = calculate_tetrachoric(data, show_progress=False)
        item_total = calculate_item_total_corr(data)
        pred_var = calculate_prediction_variance(data)
        fleiss = calculate_fleiss_kappa_score(data)

        assert 'H' in scalability
        assert len(tetrachoric) == 2
        assert len(item_total) == 2
        assert len(pred_var) == 2
        assert isinstance(fleiss, (int, float, np.floating))
