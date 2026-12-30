from utils.text_cleaner import semantic_text, skill_text


def test_html_whitespace_and_symbols():
    text = semantic_text("<p>C++  C#  .NET</p><div>Node.js scikit-learn</div>")
    assert text == "C++ C# .NET\nNode.js scikit-learn"


def test_unicode_and_contacts():
    text = semantic_text(
        "Ｐｙｔｈｏｎ\nEmail: user@example.com\nAge: 25\n"
        "Contact me at user@example.com https://example.com\nPython"
    )
    assert text.count("Python") == 1
    assert "@" not in text and "http" not in text and "Age" not in text


def test_skill_case():
    assert skill_text("Node.js PyTorch C++") == "node.js pytorch c++"


def test_text_preserves_sentence_meaning():
    assert (
        semantic_text("I do not use C++.\nI use Java.")
        == "I do not use C++.\nI use Java."
    )
