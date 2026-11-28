import numpy as np
import pytest


@pytest.fixture(scope="session")
def embedder():
    from todds import HashEmbedding
    return HashEmbedding(dimensions=512, seed=42)


@pytest.fixture(scope="session")
def synthetic_corpus():
    """5 well-separated synthetic topics, 40 docs each."""
    rng = np.random.default_rng(0)
    vocab = {
        0: ["apple", "banana", "fruit", "sweet", "orchard", "harvest", "juice", "tree"],
        1: ["goal", "match", "team", "score", "league", "coach", "striker", "cup"],
        2: ["stock", "market", "invest", "bond", "portfolio", "dividend", "trader", "index"],
        3: ["python", "code", "function", "library", "debug", "compiler", "script", "variable"],
        4: ["doctor", "patient", "clinic", "treatment", "surgery", "hospital", "diagnosis", "medicine"],
    }
    filler = ["the", "and", "with", "for", "this", "that", "from", "have"]
    texts, labels = [], []
    for label, words in vocab.items():
        for _ in range(40):
            n = rng.integers(15, 30)
            toks = [words[i] for i in rng.integers(0, len(words), size=n)]
            toks += [filler[i] for i in rng.integers(0, len(filler), size=5)]
            rng.shuffle(toks)
            texts.append(" ".join(toks))
            labels.append(label)
    return texts, np.array(labels)
