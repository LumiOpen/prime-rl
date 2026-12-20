"""Request-owned BLAS preference state for an isolated eager sampler diagnostic."""

import copy

import torch

from prime_rl.utils.parity_capture import require

ARMS = ("native", "prefer_hipblas", "restored")


class PreferenceSession:
    def __init__(self, owner, arm, selectors, *, preference=None):
        require(arm in ARMS and isinstance(owner, dict) and owner, "Invalid BLAS request owner or arm")
        self.owner, self.arm = copy.deepcopy(owner), arm
        self.selectors = selectors
        self.preference = preference or torch.backends.cuda.preferred_blas_library
        self.saved = self.preference()
        require(self.saved == torch._C._BlasBackend.Cublaslt, "Require the observed hipBLASLt preference baseline")
        self.baseline = copy.deepcopy(selectors())
        self.expected = copy.deepcopy(self.baseline)
        if arm == "prefer_hipblas":
            self.expected["linear_runtime"]["preferred_blas_backend"] = str(torch._C._BlasBackend.Cublas)
        self.record = {
            "owner": self.owner,
            "arm": arm,
            "before": self.baseline,
            "requested": "cublas" if arm == "prefer_hipblas" else None,
            "forwards": [],
            "restored": False,
            "errors": [],
        }
        self.entered = False

    def check_owner(self, owner):
        require(owner == self.owner, "BLAS request owner differs")

    def fail(self, error):
        self.record["errors"].append({"type": type(error).__name__, "message": str(error)})

    def enter(self):
        require(not self.entered and not self.record["restored"], "BLAS request already entered or restored")
        self.entered = True
        try:
            if self.arm == "prefer_hipblas":
                self.preference("cublas")
            self.record["during"] = self.check()
        except BaseException as error:
            self.fail(error)
            self.restore(self.owner)
            raise
        return copy.deepcopy(self.record)

    def check(self):
        observed = self.selectors()
        require(observed == self.expected, "Controls changed beyond the declared BLAS preference")
        return copy.deepcopy(observed)

    def forward_start(self):
        require(self.entered and not self.record["restored"], "Forward outside active BLAS request")
        require(not self.record["forwards"], "Fixed request must execute exactly one eager model forward")
        row = {"index": 0, "before": self.check(), "completed": False}
        self.record["forwards"].append(row)

    def forward_end(self, completed):
        require(len(self.record["forwards"]) == 1, "Forward end lacks its BLAS start")
        row = self.record["forwards"][0]
        row["after"] = self.check()
        row["completed"] = completed
        require(completed, "Native model forward did not return an output")

    def restore(self, owner):
        self.check_owner(owner)
        try:
            self.preference(self.saved)
            self.record["after"] = self.selectors()
            self.record["restored"] = self.preference() == self.saved and self.record["after"] == self.baseline
            require(self.record["restored"], "BLAS preference or other controls did not restore")
        except BaseException as error:
            self.record["restored"] = False
            self.fail(error)
            raise
        return copy.deepcopy(self.record)

    def finish(self, owner):
        self.check_owner(owner)
        try:
            self.check()
            require(
                len(self.record["forwards"]) == 1 and self.record["forwards"][0]["completed"],
                "BLAS request has no completed single model forward",
            )
        except BaseException as error:
            self.fail(error)
            raise
        finally:
            self.restore(owner)
        require(not self.record["errors"], "BLAS request retained an earlier failure")
        return copy.deepcopy(self.record)
