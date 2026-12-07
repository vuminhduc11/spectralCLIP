"""Prompt sets for the zero-shot experiments A0, A0b, A1, A2 (thesis 2.3.2, 3.3)."""

import open_clip
import pytest

from spectralclip.prompts.prompt_templates import (
    MECHANISM_DESCRIPTIONS,
    RADAR_DESCRIPTIONS,
    VIETNAM_GROUP_DESCRIPTIONS,
    prompt_sets,
)
from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES

FAMILIES = ["msclip", "frame", "mechanism", "mechanism_shuffled", "mechanism_radar"]
WORLDCOVER_GROUPS = {"built-up", "cropland", "grassland", "tree", "shrubland", "bare", "water", "wetland"}


def test_block_h_sets_cover_their_classes():
    assert set(RADAR_DESCRIPTIONS) == set(REBEN_CLASS_NAMES)
    assert set(VIETNAM_GROUP_DESCRIPTIONS) == WORLDCOVER_GROUPS  # scripts/eval_worldcover.GROUPS
    radar = prompt_sets("mechanism_radar")
    assert [len(s) for s in radar] == [len(MECHANISM_DESCRIPTIONS[c]) + len(RADAR_DESCRIPTIONS[c]) for c in REBEN_CLASS_NAMES]


def test_block_h_sentences_fit_and_follow_the_rules():
    tokenizer = open_clip.get_tokenizer("ViT-B-16")
    vn = [f"A Sentinel-2 image of {g}: {s}." for g, v in VIETNAM_GROUP_DESCRIPTIONS.items() for s in v]
    sents = vn + [s for c in prompt_sets("mechanism_radar") for s in c]
    assert max(int((tokenizer([s])[0] != 0).sum()) for s in sents) < 77
    text = " ".join(sents)
    for banned in ("NDVI", "NDWI", "dB", "VV", "VH", ">", "<", "0."):
        assert banned not in text


def test_every_class_has_mechanism_sentences():
    assert set(MECHANISM_DESCRIPTIONS) == set(REBEN_CLASS_NAMES)
    assert all(len(v) >= 2 for v in MECHANISM_DESCRIPTIONS.values())


@pytest.mark.parametrize("family", FAMILIES)
def test_sets_cover_19_classes_and_fit_clip_context(family):
    sets = prompt_sets(family)
    tokenizer = open_clip.get_tokenizer("ViT-B-16")
    assert len(sets) == len(REBEN_CLASS_NAMES)
    lengths = [int((tokenizer([s])[0] != 0).sum()) for cls in sets for s in cls]
    assert max(lengths) < 77, "a sentence would be truncated by the CLIP text encoder"


def test_a1_and_a2_differ_only_in_the_description():
    a1, a2 = prompt_sets("mechanism"), prompt_sets("mechanism_shuffled")
    assert all(x != y for x, y in zip(a1, a2)), "every class must get another class's sentences"
    for name, s1, s2 in zip(REBEN_CLASS_NAMES, a1, a2):
        frame = f"A Sentinel-2 image of {name}:"
        assert all(s.startswith(frame) for s in s1 + s2)


def test_descriptions_avoid_index_names_and_thresholds():
    """Chapter 1 rule: mechanisms, not index values (e.g. 'NDVI > 0.6')."""
    text = " ".join(s for v in MECHANISM_DESCRIPTIONS.values() for s in v)
    for banned in ("NDVI", "NDWI", "NDBI", "NDMI", ">", "<", "0."):
        assert banned not in text
