'''
Functions to compute fast distance covariance using mergesort.
'''

import numpy as np

from ._utils import _jit, _transform_to_2d


@_jit
def _compute_weight_sums(y, weights):
    """TODO: Implement this function"""
    # Get the sorted indices of y
    sorted_indices = np.argsort(y.ravel())
    
    # Sort weights according to y's order
    weights_sorted = weights[sorted_indices]
    
    # Compute cumulative sums for each column
    cumsum_weights = np.cumsum(weights_sorted, axis=0)
    
    # Reorder back to original order
    result = np.empty_like(cumsum_weights)
    result[sorted_indices] = cumsum_weights
    
    return result


def _compute_aijbij_term(x, y):
    # x must be sorted
    n = len(x)

    weights = np.hstack((np.ones_like(y), y, x, x * y))
    weight_sums = _compute_weight_sums(y, weights)

    term_1 = (x * y).T @ weight_sums[:, 0]
    term_2 = x.T @ weight_sums[:, 1]
    term_3 = y.T @ weight_sums[:, 2]
    term_4 = np.sum(weight_sums[:, 3])

    # First term in the equation
    sums_term = term_1 - term_2 - term_3 + term_4

    # Second term in the equation
    sum_x = np.sum(x)
    sum_y = np.sum(y)
    cov_term = n * x.T @ y - np.sum(sum_x * y + sum_y * x) + sum_x * sum_y

    d = 4 * sums_term - 2 * cov_term

    return d.item()


def _compute_row_sums(x):
    # x must be sorted

    x = x.ravel()
    n_samples = len(x)

    term_1 = (2 * np.arange(1, n_samples + 1) - n_samples) * x

    sums = np.cumsum(x)

    term_2 = sums[-1] - 2 * sums

    return term_1 + term_2


def _distance_covariance_sqr_mergesort_generic(x, y,
                                               *, exponent=1, unbiased=False):

    if exponent != 1:
        raise ValueError(f"Exponent should be 1 but is {exponent} instead.")

    n = len(x)

    x = _transform_to_2d(x)
    y = _transform_to_2d(y)

    # Sort x in ascending order
    ordered_indexes = np.argsort(x, axis=0).ravel()
    x = x[ordered_indexes]
    y = y[ordered_indexes]

    aijbij = _compute_aijbij_term(x, y)
    a_i = _compute_row_sums(x.ravel())

    ordered_indexes_y = np.argsort(y.ravel())
    b_i_perm = _compute_row_sums(y.ravel()[ordered_indexes_y])
    b_i = np.empty_like(b_i_perm)
    b_i[ordered_indexes_y] = b_i_perm

    a_dot_dot = np.sum(a_i)
    b_dot_dot = np.sum(b_i)

    sum_ab = a_i.T @ b_i

    if unbiased:
        d3 = (n - 3)
        d2 = (n - 2)
        d1 = (n - 1)
    else:
        d3 = d2 = d1 = n

    d_cov = (aijbij / n / d3 - 2 * sum_ab / n / d2 / d3 +
             a_dot_dot / n * b_dot_dot / d1 / d2 / d3)

    return d_cov
