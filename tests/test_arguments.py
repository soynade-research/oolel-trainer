"""Offline checks for training CLI options."""

import pytest

from src.arguments import build_parser

BASE = ["--model_name_or_path", "local-model", "--dataset_name", "local-data"]


@pytest.mark.parametrize(
    "flags, expected",
    [
        ([], False),
        (["--gradient_checkpointing"], True),
        (["--no-gradient_checkpointing"], False),
    ],
)
def test_checkpointing_flags(flags, expected):
    """Explicit positive and negative flags retain boolean semantics."""
    assert build_parser().parse_args(BASE + flags).gradient_checkpointing is expected


def test_false_string_is_rejected_instead_of_enabling_checkpointing():
    """The old misleading string form must not silently turn the flag on."""
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(BASE + ["--gradient_checkpointing", "False"])
    assert error.value.code == 2
