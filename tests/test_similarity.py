import pytest

from app.similarity_engine import cosine_similarity, score_match
from utils.config import ProjectError
from utils.skill_extractor import JobSkills


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([1, 2], [1, 2], 1),
        ([1, 0], [0, 1], 0),
        ([1, 0], [-1, 0], -1),
        ([0, 0], [1, 0], 0),
    ],
)
def test_cosine(a, b, expected):
    assert cosine_similarity(a, b) == pytest.approx(expected)


def test_weighted(config):
    match = score_match(
        0.85,
        {"Python", "Git"},
        JobSkills(frozenset({"Python", "SQL"}), frozenset({"AWS"}), "test"),
        config,
    )
    assert match.semantic == 85
    assert match.coverage == 50
    assert match.overall == pytest.approx(74.5)
    assert match.missing == ("SQL",)
    assert match.additional == ("Git",)


def test_no_target(config):
    match = score_match(0.6, set(), JobSkills(frozenset(), frozenset(), "none"), config)
    assert match.coverage is None
    assert match.overall == 60


def test_negative_clamped(config):
    match = score_match(
        -0.2, set(), JobSkills(frozenset({"Python"}), frozenset(), "x"), config
    )
    assert match.overall == 0


def test_bad_vector():
    with pytest.raises(ProjectError):
        cosine_similarity([1], [1, 2])
