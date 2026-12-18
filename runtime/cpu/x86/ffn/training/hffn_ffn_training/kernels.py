"""Entry point of the x86 leaf for the shared ``step.py``: the slots entry of the dual route of the shared x86 inference
kernel. The N = 1 route is the owner's dispatch (``hffn_x86_common``); the sidecar is built and loaded once
per kernel instance at the first n == 1 call, so an N >= 2-only instance never loads it."""
import ctypes

from hffn_x86_common.inference import _F, _I, _L, _P, InferenceKernel as _InferenceKernel, TrainingInferenceForward, _bind, inference_n1_lib  # noqa: F401

INFERENCE_MIN_N = 1


class _RouteView:
    """The kernel as the owner's route reads it: the plain entry bound by the base class, and the N = 1 sidecar
    entry loaded lazily at the first access (the first n == 1 call), once per kernel instance."""

    def __init__(self, kernel):
        self._kernel = kernel
        self.forward_dual_slots_nt = kernel.forward_dual_slots_nt

    @property
    def forward_dual_slots_n1_nt(self):
        kernel = self._kernel
        if kernel._n1_lib is None:
            kernel._n1_lib = ctypes.CDLL(str(inference_n1_lib()))
            kernel.forward_dual_slots_n1_nt = _bind(kernel._n1_lib, "hffn_compact_forward_dual_slots_n1_nt_f32",
                                                     [_I] + [_P] * 12 + [_I] * 3 + [_P] * 6)
        return kernel.forward_dual_slots_n1_nt


class InferenceKernel(_InferenceKernel):
    """The leaf's kernel: the owner's n == 1 dispatch. The base class binds ``forward_dual_slots_nt`` as an
    instance attribute, which shadows a method override of the same name (the v1 defect), so here the owner's
    route method is set as the instance attribute: one dispatch, in the owner."""

    def __init__(self, path):
        super().__init__(path)
        self._route = TrainingInferenceForward(_RouteView(self))
        self.forward_dual_slots_nt = self._route.forward_dual_slots_nt
