# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Single-output weighted MSE matching the validated paper training arithmetic."""
from sklearn.tree._criterion cimport RegressionCriterion
from sklearn.tree._tree cimport SIZE_t
from libc.stdint cimport uintptr_t

ctypedef double (*power_fn)(double, double) noexcept nogil
cdef power_fn square_func


def configure(runtime):
    """Load and retain the validated runtime whose pow implements x squared."""
    global square_func, _runtime
    import ctypes

    _runtime = ctypes.CDLL(runtime)
    square_func = <power_fn><uintptr_t>ctypes.cast(_runtime.pow, ctypes.c_void_p).value


cdef class CompatMSE(RegressionCriterion):
    def __init__(self, n_outputs, n_samples):
        if n_outputs != 1 or square_func == NULL:
            raise ValueError("Expect a configured runtime and one target")

    cdef double node_impurity(self) noexcept nogil:
        cdef double w = self.weighted_n_node_samples
        return self.sq_sum_total / w - square_func(self.sum_total[0] / w, 2.)

    cdef double proxy_impurity_improvement(self) noexcept nogil:
        cdef double a = self.sum_left[0]
        cdef double b = self.sum_right[0]
        return a * a / self.weighted_n_left + b * b / self.weighted_n_right

    cdef void children_impurity(self, double* il, double* ir) noexcept nogil:
        cdef SIZE_t k, i
        cdef double left = 0., w = 1., y
        cdef double a = self.weighted_n_left
        cdef double b = self.weighted_n_right
        for k in range(self.start, self.pos):
            i = self.sample_indices[k]
            if self.sample_weight is not None:
                w = self.sample_weight[i]
            y = self.y[i, 0]
            left += w * y * y
        il[0] = left / a - square_func(self.sum_left[0] / a, 2.)
        ir[0] = (self.sq_sum_total - left) / b - square_func(self.sum_right[0] / b, 2.)
