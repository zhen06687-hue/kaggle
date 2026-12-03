import numpy as np
import pytest

from src.data.spectra import clean_spectrum, spectrum_fingerprint


def test_cleaning_keeps_arrays_aligned_through_filter_sort_and_topk():
    result = clean_spectrum([80, 20, 150, 40, 60], [2, 4, 100, 1, 3], 100, top_k=3)
    np.testing.assert_allclose(result.mzs, [20, 60, 80])
    np.testing.assert_allclose(result.intensities, [1, .75, .5])
    np.testing.assert_allclose(result.neutral_losses, [80, 40, 20])
    assert result.original_peak_count == 5
    assert result.dropped_peak_count == 2


def test_relative_floor_is_based_on_valid_precursor_window():
    result = clean_spectrum([40, 60, 200], [1e-5, 1, 1e9], 100,
                            relative_intensity_floor=1e-4)
    assert result.mzs.tolist() == [60]
    assert result.intensities.tolist() == [1]


def test_nonfinite_and_nonpositive_peaks_are_removed_without_pair_shift():
    result = clean_spectrum([10, np.nan, -2, 30, 40, 50],
                            [1, 7, 3, np.inf, -1, 2], 100)
    np.testing.assert_allclose(result.mzs, [10, 50])
    np.testing.assert_allclose(result.intensities, [.5, 1])


def test_equal_intensity_topk_boundary_is_order_independent_for_distinct_masses():
    first = clean_spectrum([30, 10, 20], [1, 1, 1], 100, top_k=2)
    second = clean_spectrum([20, 30, 10], [1, 1, 1], 100, top_k=2)
    np.testing.assert_equal(first.mzs, second.mzs)
    assert first.mzs.tolist() == [10, 20]


def test_plus_two_da_isotope_boundary_and_negative_neutral_loss_are_preserved():
    result = clean_spectrum([100, 102, 102.00001], [1, .5, .7], 100)
    assert result.mzs.tolist() == [100, 102]
    assert result.neutral_losses.tolist() == [0, -2]


@pytest.mark.parametrize("mzs,intensities", [(None, None), ([], []), ([30], [0])])
def test_empty_or_zero_spectrum_produces_valid_empty_output(mzs, intensities):
    result = clean_spectrum(mzs, intensities, 100)
    assert len(result.mzs) == len(result.intensities) == len(result.neutral_losses) == 0


@pytest.mark.parametrize("mzs,intensities", [([10, 20], [1]), (None, [1]), ([[10]], [[1]])])
def test_malformed_arrays_raise(mzs, intensities):
    with pytest.raises(ValueError):
        clean_spectrum(mzs, intensities, 100)


@pytest.mark.parametrize("precursor", [None, np.nan, np.inf, -1, 0])
def test_invalid_precursor_is_not_silently_cleaned(precursor):
    with pytest.raises(ValueError):
        clean_spectrum([10], [1], precursor)


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"top_k": True},
                                    {"relative_intensity_floor": -1},
                                    {"relative_intensity_floor": np.nan},
                                    {"precursor_tolerance_da": -2}])
def test_invalid_cleaning_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        clean_spectrum([10], [1], 100, **kwargs)


def test_fingerprint_is_exact_pair_content_and_order_invariant():
    base = spectrum_fingerprint([10, 20], [.5, 1])
    assert base == spectrum_fingerprint([20, 10], [1, .5])
    assert base != spectrum_fingerprint([10, 20], [1, .5])
    assert base != spectrum_fingerprint([10.00000001, 20], [.5, 1])


@pytest.mark.parametrize("mzs,intensities", [([], []), ([10], [np.nan]), ([10], [1, 2])])
def test_invalid_fingerprint_has_no_valid_hash(mzs, intensities):
    assert spectrum_fingerprint(mzs, intensities) is None
