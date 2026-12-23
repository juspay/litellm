import json
import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(
    0, os.path.abspath("../../..")
)  # Adds the parent directory to the system path

from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler
from litellm.types.guardrails import SupportedGuardrailIntegrations


def test_initialize_presidio_guardrail():
    """
    Test that initialize_guardrail correctly uses registered initializers
    for presidio guardrail
    """
    # Setup test data for a non-custom guardrail (using Presidio as an example)
    test_guardrail = {
        "guardrail_name": "test_presidio_guardrail",
        "litellm_params": {
            "guardrail": SupportedGuardrailIntegrations.PRESIDIO.value,
            "mode": "pre_call",
            "presidio_analyzer_api_base": "https://fakelink.com/v1/presidio/analyze",
            "presidio_anonymizer_api_base": "https://fakelink.com/v1/presidio/anonymize",
        },
    }

    # Call the initialize_guardrail method
    guardrail_handler = InMemoryGuardrailHandler()
    result = guardrail_handler.initialize_guardrail(
        guardrail=test_guardrail,
    )

    assert result["guardrail_name"] == "test_presidio_guardrail"
    assert (
        result["litellm_params"].guardrail
        == SupportedGuardrailIntegrations.PRESIDIO.value
    )
    assert result["litellm_params"].mode == "pre_call"


def test_config_custom_code_guardrail_fails_at_initialization():
    from litellm.proxy.guardrails.guardrail_registry import (
        IN_MEMORY_GUARDRAIL_HANDLER,
        guardrail_class_registry,
        guardrail_initializer_registry,
    )
    from litellm.proxy.guardrails.init_guardrails import init_guardrails_v2

    assert "custom_code" not in guardrail_initializer_registry
    assert "custom_code" not in guardrail_class_registry
    in_memory_before = dict(IN_MEMORY_GUARDRAIL_HANDLER.IN_MEMORY_GUARDRAILS)

    with pytest.raises(ValueError, match="custom_code guardrails are not supported in this build"):
        init_guardrails_v2(
            all_guardrails=[
                {
                    "guardrail_name": "legacy-custom-code",
                    "litellm_params": {
                        "guardrail": "custom_code",
                        "mode": "pre_call",
                        "custom_code": "def apply_guardrail(inputs, request_data, input_type):\n    return allow()",
                    },
                }
            ]
        )

    assert IN_MEMORY_GUARDRAIL_HANDLER.IN_MEMORY_GUARDRAILS == in_memory_before
