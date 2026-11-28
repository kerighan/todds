"""todds: topic detection from co-occurrence graphs + modern embeddings."""

from .community import detect_communities
from .embeddings import (CachedEmbedding, HashEmbedding, OpenAIEmbedding,
                         SentenceTransformerEmbedding, make_embedder)
from .graph import CoGraph, build_cograph, build_graph
from .keywords import extract_keywords
from .metrics import diversity, evaluate, npmi_coherence, umass_coherence
from .model import TopicModel, TopicResult, get_topics
from .preprocessing import preprocess, tokenize

__version__ = "0.4.0"

__all__ = [
    "TopicModel", "TopicResult", "get_topics",
    "preprocess", "tokenize", "build_graph", "build_cograph", "CoGraph",
    "detect_communities", "extract_keywords",
    "OpenAIEmbedding", "SentenceTransformerEmbedding", "HashEmbedding",
    "CachedEmbedding", "make_embedder",
    "evaluate", "npmi_coherence", "umass_coherence", "diversity",
    "__version__",
]
