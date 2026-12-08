"""Real BAAI/bge-small-en-v1.5. Skipped unless: pytest --runslow -m slow"""

import numpy as np
import pytest

from app.embeddings import LocalEmbedder

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def embedder():
    return LocalEmbedder()


def test_real_model_dims_norm_and_ranking(embedder):
    docs = embedder.embed_documents([
        "Backend Engineer\nAcme\nBengaluru, India\n\nBuild Python and FastAPI services on Postgres.",
        "Pastry Chef\nBakery Co\nParis\n\nLaminate dough and run the morning bake.",
        "Frontend Engineer\nAcme\nRemote\n\nBuild React and TypeScript UIs.",
    ])
    assert docs.shape == (3, 384) and docs.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-5)

    q = embedder.embed_query("python backend developer")
    scores = docs @ q
    assert scores.argmax() == 0
    assert scores[0] > scores[1]

    q2 = embedder.embed_query("react frontend remote")
    assert (docs @ q2).argmax() == 2
