"""BM25 pieces shared by all three stores: tokenizer, term hashing and weights.

score(q, d) = sum over query terms t of
    IDF(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * len(d) / avgdl))
IDF(t)      = ln((N - df(t) + 0.5) / (df(t) + 0.5) + 1)

How each store computes it:
- pgvector: everything in SQL at query time from a chunk_terms table, so it is
  exact BM25 over the current corpus.
- Qdrant: the document side (tf part) is stored as a sparse vector; Qdrant
  applies IDF itself (Modifier.IDF) from its live document frequencies.
- Pinecone: the document side is stored in a sparse index; IDF comes from
  corpus statistics (chunks.jsonl) and is put in the query vector.

Qdrant and Pinecone store the tf part with a fixed AVG_DOC_LEN, so a vector
never has to be rewritten when other documents are added or removed.
"""
import json
import math
import re
import zlib
from collections import Counter
from functools import lru_cache
from pathlib import Path

from nltk.stem import PorterStemmer

K1 = 1.2
B = 0.75
# Mean chunk length in tokens, measured on the MyCompany corpus (data/pdfs): mean 114, median 108.
# If you change this or the tokenizer, rebuild the stored sparse vectors:
# qdrant_db.rebuild_bm25(...) and pinecone_db.sync_sparse(..., rebuild=True).
AVG_DOC_LEN = 114

STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being
below between both but by can did do does doing down during each few for from further had has
have having he her here hers herself him himself his how i if in into is it its itself just me
more most my myself no nor not now of off on once only or other our ours ourselves out over own
same she should so some such than that the their theirs them themselves then there these they
this those through to too under until up very was we were what when where which while who whom
why will with would you your yours yourself yourselves also however thus et al eg ie via
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_stemmer = PorterStemmer()


@lru_cache(maxsize=50_000)
def _stem(word: str) -> str:
    return _stemmer.stem(word)


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords and 1-char tokens, stem.

    "Constraint-Margin" -> ["constraint", "margin"]; "patching" -> "patch".
    """
    return [
        _stem(tok) for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) > 1 and tok not in STOPWORDS
    ]


def term_index(term: str) -> int:
    """Stable 32-bit ID of a term: the sparse vector index in Qdrant and Pinecone."""
    return zlib.crc32(term.encode("utf-8"))


def idf(n_docs: int, df: int) -> float:
    return math.log((n_docs - df + 0.5) / (df + 0.5) + 1)


def doc_sparse_vector(text: str, avg_doc_len: float = AVG_DOC_LEN):
    """Document side of BM25 as (indices, values): the saturated, length-
    normalised term frequency of every term in the chunk."""
    tokens = tokenize(text)
    tf = Counter(tokens)
    norm = K1 * (1 - B + B * len(tokens) / avg_doc_len)
    weights = {}
    for term, count in tf.items():
        idx = term_index(term)
        weights[idx] = weights.get(idx, 0.0) + count * (K1 + 1) / (count + norm)
    return list(weights), list(weights.values())


def query_terms(text: str) -> list[str]:
    """Unique query terms, in order (BM25 ignores repeats in the query)."""
    return list(dict.fromkeys(tokenize(text)))


def query_sparse_vector(text: str, stats: "CorpusStats | None" = None):
    """Query side as (indices, values). Weight 1 per term when the store adds
    IDF itself (Qdrant); IDF per term when it cannot (Pinecone)."""
    weights = {}
    for term in query_terms(text):
        w = 1.0 if stats is None else stats.idf(term)
        if w > 0:
            weights[term_index(term)] = weights.get(term_index(term), 0.0) + w
    return list(weights), list(weights.values())


class CorpusStats:
    """Document frequencies over the chunk corpus, for query-side IDF."""

    def __init__(self, texts):
        self.n_docs = 0
        self.df = Counter()
        for text in texts:
            self.n_docs += 1
            self.df.update(set(tokenize(text)))

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return idf(self.n_docs, df) if df else 0.0  # unseen terms cannot match anything

    @classmethod
    def from_jsonl(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.loads(line)["text"] for line in f if line.strip())


@lru_cache(maxsize=4)
def load_corpus_stats(path: str | None = None) -> CorpusStats:
    """Corpus stats from the local chunk store (cached per process)."""
    from paths import CHUNKS_PATH
    path = path or str(CHUNKS_PATH)
    return CorpusStats.from_jsonl(path)
