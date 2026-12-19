"""A finite exported tensor does not establish that the optimizer trained it."""

import pytest
import torch

import audit_tensors
from test_audit_tensors import fixture


def test_omitted_parameter_with_valid_remaining_counters_is_rejected(tmp_path):
    def omit_bias(app):
        del app["optimizers"]["state"]["bias"]
        app["optimizers"]["param_groups"][0]["params"].remove("bias")

    args = fixture(tmp_path, change_state=omit_bias)
    with pytest.raises(ValueError, match="Optimizer membership must exactly cover"):
        audit_tensors.audit(*args, lambda row: None)


def test_persistent_buffer_requires_a_separate_typed_audit(tmp_path):
    def add_buffer(app):
        app["model"]["persistent_buffer"] = torch.ones(2)

    def export_buffer(values):
        values["persistent_buffer"] = torch.ones(2, dtype=torch.bfloat16)

    args = fixture(tmp_path, change_state=add_buffer, change_export=export_buffer)
    with pytest.raises(ValueError, match="persistent buffers and frozen saved tensors are unsupported"):
        audit_tensors.audit(*args, lambda row: None)


def test_success_explicitly_states_model_optimizer_coverage(tmp_path):
    result = audit_tensors.audit(*fixture(tmp_path), lambda row: None)
    assert result["all_saved_model_tensors_have_optimizer_state"] is True
    assert result["release_eligible"] is False
    assert result["descendant_reuse_allowed"] is False
