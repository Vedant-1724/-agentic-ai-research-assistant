"""Offline prompt selection tests; no external services or graph required."""
from hashlib import sha256
import pytest

from src.prompts.variants import (
    BASELINE_VERSION, CUSTOMISED_VERSION, CUSTOMISATION,
    select_prompt, prompt_metadata,
)

BASE = "Original baseline.\n"


def test_baseline_byte_preserved():
    assert select_prompt("baseline", baseline_prompt=BASE) == BASE


def test_customised_extends_baseline():
    assert select_prompt("customised", baseline_prompt=BASE) == BASE + CUSTOMISATION


def test_customised_policy():
    text = select_prompt("customised", baseline_prompt=BASE)
    for term in ("TechMentor", "retrieve_documents", "calculator", "web_search",
                 "further reading", "never send private", "execution limits"):
        assert term in text


@pytest.mark.parametrize("variant", ["unknown", "", None])
def test_invalid_variant(variant):
    with pytest.raises(ValueError, match="Unknown prompt variant"):
        select_prompt(variant, baseline_prompt=BASE)


@pytest.mark.parametrize("baseline", ["", "  ", None])
def test_invalid_baseline(baseline):
    with pytest.raises(ValueError, match="nonempty baseline"):
        select_prompt("baseline", baseline_prompt=baseline)


def test_metadata_is_stable_and_distinct():
    baseline = prompt_metadata("baseline", baseline_prompt=BASE)
    custom = prompt_metadata("customised", baseline_prompt=BASE)
    assert baseline["version"] == BASELINE_VERSION
    assert custom["version"] == CUSTOMISED_VERSION
    assert baseline["sha256"] == sha256(BASE.encode()).hexdigest()
    assert custom["sha256"] == sha256((BASE + CUSTOMISATION).encode()).hexdigest()
    assert baseline["sha256"] != custom["sha256"]
    assert custom == prompt_metadata("customised", baseline_prompt=BASE)
