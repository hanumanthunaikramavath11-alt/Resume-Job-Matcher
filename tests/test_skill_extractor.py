from utils.skill_extractor import SkillExtractor


def test_case_aliases_unique(extractor):
    assert extractor.extract(
        "PyTorch pytorch sklearn Scikit-learn ML Machine Learning"
    ) == {"PyTorch", "Scikit-learn", "Machine Learning"}


def test_symbols_and_boundaries(extractor):
    assert extractor.extract("Skills: C++, C#, JavaScript, .NET, Node.js") == {
        "C++",
        "C#",
        "JavaScript",
        ".NET",
        "Node.js",
    }
    assert extractor.extract("JavaScript careers rarely organize") == {"JavaScript"}


def test_short_context(extractor):
    assert {"C", "R", "Go"} <= extractor.extract("Programming languages: C, R, Go")
    assert extractor.extract("go to the store; a car was red") == set()


def test_multiword(extractor):
    assert {"Named Entity Recognition", "REST APIs", "RAG"} <= extractor.extract(
        "Named entity recognition and RESTful APIs for retrieval-augmented generation"
    )


def test_fuzzy(extractor, config):
    flexible = SkillExtractor(config.taxonomy_path, threshold=85)
    assert "TensorFlow" in flexible.extract("TensorFlw")
    assert "TensorFlow" not in flexible.extract("TensorFlw", fuzzy=False)
    assert "TensorFlow" not in extractor.extract("telephone network")


def test_required_preferred(extractor):
    result = extractor.job_skills(
        "Required skills:\nPython, SQL\nPreferred skills:\nDocker, AWS"
    )
    assert result.target == {"Python", "SQL"}
    assert result.preferred == {"Docker", "AWS"}


def test_unclassified(extractor):
    result = extractor.job_skills("Build APIs with Python and FastAPI.")
    assert result.target == {"Python", "FastAPI"}
    assert "unclassified" in result.basis


def test_negation(extractor):
    assert "Docker" not in extractor.extract("No experience with Docker.")


def test_more_ambiguous_terms(extractor):
    assert (
        extractor.extract("Experience working with C-level leaders and R&D teams.")
        == set()
    )
    assert "Go" not in extractor.extract(
        "Go to the next stage of the development process."
    )
    assert "Computer Vision" not in extractor.extract("Submit your CV and experience.")
    assert {"C", "R"} <= extractor.extract("Programming languages: c, r")
