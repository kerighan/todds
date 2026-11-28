"""Text preprocessing: cleaning, number normalization, light NER (proper nouns /
acronyms via case statistics), stopwords, df filtering, lemmatization/stemming."""

from __future__ import annotations

import re
from collections import Counter
from typing import Sequence

# --- stopwords ---------------------------------------------------------------

_FRENCH_STOPWORDS = set("""
le la les un une des du de d au aux et ou où en dans par pour sur sous entre vers chez sans
avec contre après avant pendant depuis jusqu'à tant que
je tu il elle on nous vous ils elles me te se lui leur y
ce cet cette ces son sa ses mon ma mes ton ta tes notre nos votre vos leur leurs
que qui quoi dont comment pourquoi quand combien
ne n pas plus moins très trop aussi bien encore déjà toujours jamais souvent parfois
être avoir faire aller voir savoir pouvoir vouloir falloir dire mettre prendre donner
fait font était étaient été eu avait avaient
cela ça ceci là y a-t-il
oui non si mais car ni
tel telle tels telles quelque quelques plusieurs chaque tout toute tous toutes
autre autres même mêmes
""".split())

try:  # english stopwords from sklearn (no download needed)
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as _EN
    _ENGLISH_STOPWORDS = set(_EN)
except Exception:  # pragma: no cover
    _ENGLISH_STOPWORDS = set()

_EXTRA_EN = set("""would could should may might must shall will can cannot dont doesnt didnt
isnt arent wasnt werent im ive youre hes shes its were weve theyve
don doesn didn isn aren wasn weren hasn haven hadn wouldn couldn shouldn won ain
""".split())   # last line: what is left of "don't", "doesn't"... after tokenization

STOPWORDS = {"en": _ENGLISH_STOPWORDS | _EXTRA_EN, "fr": _FRENCH_STOPWORDS}

_STOP_CACHE: dict[str, set[str]] = {}


def get_stopwords(lang: str = "en") -> set[str]:
    """Stop words for ``lang`` (ISO 639-1). English uses the built-in list (kept stable
    for reproducibility); other languages add the ``stopwordsiso`` lists when the package
    is installed (``pip install todds[multilingual]``, ~60 languages). Unknown language
    without ``stopwordsiso``: empty set (the ``max_df`` filter still removes the most
    frequent function words)."""
    if lang not in _STOP_CACHE:
        words = set(STOPWORDS.get(lang, set()))
        if lang != "en":
            try:
                import stopwordsiso
                if stopwordsiso.has_lang(lang):
                    words |= set(stopwordsiso.stopwords(lang))
            except ImportError:
                pass
        _STOP_CACHE[lang] = words
    return _STOP_CACHE[lang]

# --- cleaning ----------------------------------------------------------------

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF"
    "\U00002190-\U000021FF\U0000FE0F\U0000200D]+", flags=re.UNICODE)
_WORD_RE = re.compile(r"[a-zàâäéèêëîïôöùûüçœæ]+", re.UNICODE)          # lowercased words
_WORD_CASE_RE = re.compile(r"[^\W\d_]+")                               # any unicode letter (œ, ß, ñ…)                      # case kept
_SPECIAL_RE = re.compile(r"(?:num~?|ent):[^\s]+")                     # num:... num~... ent:...


def strip_noise(text: str) -> str:
    """Remove URLs / emails / emojis, keep case (needed for NER). Each regex only runs
    when a cheap substring test says it can match."""
    if "http" in text or "www." in text:
        text = _URL_RE.sub(" ", text)
    if "@" in text:
        text = _EMAIL_RE.sub(" ", text)
    if not text.isascii():
        text = _EMOJI_RE.sub(" ", text)
    return text


def clean_text(text: str) -> str:
    return strip_noise(text).lower()


# --- number normalization ------------------------------------------------------
# "15 000" / "15,000" / "15k" / "15 mille" -> num:15000  ;  bucket num~1.5e+04
# links close values (15000, 15k, 15 200 all share num~1.5e+04).

_NUM_RE = re.compile(
    r"(?<![\w.])(\d{1,3}(?:[ \u00a0.,]\d{3})+|\d+(?:[.,]\d+)?)"
    r"\s*(milliards?|millions?|mille|k|m|b|bn|%|pour\s?cent)?(?![A-Za-zÀ-ÿ])",
    re.IGNORECASE,
)
_MULT = {"k": 1e3, "mille": 1e3, "m": 1e6, "million": 1e6, "millions": 1e6,
         "b": 1e9, "bn": 1e9, "milliard": 1e9, "milliards": 1e9,
         "%": 1.0, "pourcent": 1.0, "pour cent": 1.0}


def _num_value(numstr: str, suffix: str | None) -> float:
    if re.fullmatch(r"\d{1,3}(?:[ \u00a0.,]\d{3})+", numstr):
        v = float(re.sub(r"[ \u00a0.,]", "", numstr))      # thousands separators
    else:
        v = float(numstr.replace(",", "."))                # decimal comma
    return v * _MULT.get((suffix or "").strip().lower(), 1.0)


def replace_numbers(text: str) -> str:
    """Replace every number by two canonical tokens: exact + 2-significant-digit bucket."""
    def repl(m):
        v = _num_value(m.group(1), m.group(2))
        if v <= 0:
            return " "
        return f" num:{v:.6g} num~:{v:.2g} "
    return _NUM_RE.sub(repl, text)


# --- light NER: proper nouns & acronyms via case statistics --------------------

def find_proper_nouns(raw_texts: Sequence[str], lang: str = "en",
                      min_count: int = 3, maj_ratio: float = 0.8) -> set[str]:
    """A word is a proper noun if >= maj_ratio of its occurrences start with an
    uppercase letter (and it is not a stopword). All-caps 2-6 letter words are
    acronyms and always count as proper nouns. Purely frequency-based: no POS
    tagger, O(corpus)."""
    tot, maj = Counter(), Counter()
    acro: set[str] = set()
    for t in raw_texts:
        for w in _WORD_CASE_RE.findall(t):
            wl = w.lower()
            tot[wl] += 1
            if w[0].isupper():
                maj[wl] += 1
            if w.isupper() and 2 <= len(w) <= 6:
                acro.add(wl)
    stop = get_stopwords(lang)
    proper = {w for w in acro if w not in stop}
    proper |= {w for w, c in tot.items()
               if c >= min_count and w not in stop and w not in acro
               and maj[w] >= maj_ratio * c}
    return proper


# --- tokenization ---------------------------------------------------------------

def _tokenize_one(text: str, lang: str, proper: set[str], min_len: int) -> list[str]:
    """Tokenize a text already passed through :func:`strip_noise`."""
    stop = get_stopwords(lang)
    out: list[str] = []
    if not proper and "num" not in text:           # fast path: plain words only
        return [w for w in _WORD_CASE_RE.findall(text.lower())
                if len(w) >= min_len and w not in stop]
    for part in re.split(r"((?:num~?|ent):[^\s]+)", text):
        if part.startswith(("num:", "num~", "ent:")):
            out.append(part.lower())
            continue
        for w in _WORD_CASE_RE.findall(part):
            wl = w.lower()
            if wl in proper:
                out.append("ent:" + wl)
                continue
            if len(wl) >= min_len and wl not in stop:
                out.append(wl)
    return out


def tokenize(text: str, lang: str = "en", min_len: int = 3) -> list[str]:
    """Standalone tokenizer (no number/entity features) — kept for compatibility."""
    stop = get_stopwords(lang)
    tokens = _WORD_RE.findall(clean_text(text))
    return [t for t in tokens if len(t) >= min_len and t not in stop]


# --- normalization: lemmatize / snowball stem / none (lazy nltk) ---------------

_NORMALIZERS: dict[tuple[str, str], object] = {}

_NLTK_LANG = {"en": "english", "fr": "french", "de": "german", "es": "spanish",
              "it": "italian", "pt": "portuguese"}


def _get_normalizer(lang: str, stemmer: str):
    key = (lang, stemmer)
    if key in _NORMALIZERS:
        return _NORMALIZERS[key]
    norm = None
    nltk_lang = _NLTK_LANG.get(lang, "english")
    try:
        if stemmer == "lemmatize" and lang == "en":
            from nltk.stem import WordNetLemmatizer
            w = WordNetLemmatizer()
            w.lemmatize("test")  # force wordnet corpus load
            norm = w
        elif stemmer == "snowball":
            from nltk.stem import SnowballStemmer
            norm = SnowballStemmer(nltk_lang)
    except Exception:
        norm = None
    _NORMALIZERS[key] = norm
    return norm


def normalize_tokens(tokens: list[str], lang: str = "en", stemmer: str = "lemmatize") -> list[str]:
    if stemmer == "none":
        return tokens
    n = _get_normalizer(lang, stemmer)
    if n is None:
        return tokens
    out = []
    for t in tokens:
        if t.startswith(("num:", "num~", "ent:")):   # never stem special tokens
            out.append(t)
            continue
        try:
            out.append(n.lemmatize(t) if hasattr(n, "lemmatize") else n.stem(t))
        except Exception:
            out.append(t)
    return out


def lemmatize_tokens(tokens: list[str], lang: str = "en") -> list[str]:
    """Deprecated alias kept for compatibility."""
    return normalize_tokens(tokens, lang=lang, stemmer="lemmatize")


# --- df filtering ----------------------------------------------------------------

def filter_by_df(
    tokenized: Sequence[Sequence[str]],
    min_df: float = 5,
    max_df: float = 0.3,
    max_features: int | None = None,
) -> tuple[list[list[str]], list[str]]:
    """Keep tokens whose document frequency is in [min_df, max_df * n_docs]."""
    n_docs = len(tokenized)
    min_count = min_df if isinstance(min_df, int) else min_df * n_docs
    max_count = max_df * n_docs if isinstance(max_df, float) else max_df

    df = Counter()
    for toks in tokenized:
        df.update(set(toks))

    vocab = [w for w, c in df.items() if min_count <= c <= max_count]
    vocab.sort(key=lambda w: (-df[w], w))
    if max_features is not None:
        vocab = vocab[:max_features]
    keep = set(vocab)
    filtered = [[t for t in toks if t in keep] for toks in tokenized]
    return filtered, sorted(vocab)


def preprocess(
    texts: Sequence[str],
    lang: str = "en",
    min_df: float = 5,
    max_df: float = 0.3,
    max_features: int | None = None,
    min_len: int = 3,
    stemmer: str = "lemmatize",
    lemmatize: bool | None = None,   # deprecated alias for stemmer
    numbers: bool = False,           # normalize numbers to num:/num~ tokens
    entities: bool = False,          # tag proper nouns/acronyms as ent: tokens
    entity_min_count: int = 3,
    bigrams: float = 0.0,            # NPMI threshold for merging collocations (0 = off)
) -> list[list[str]]:
    """Full preprocessing pipeline -> list of token lists (aligned with input order).

    stemmer: "lemmatize" (WordNet, en only) | "snowball" | "none".
    numbers: replace "15 000" / "15k" / "15 mille" by canonical num tokens.
    entities: tag case-detected proper nouns & acronyms as ent: tokens.
    """
    if lemmatize is not None:  # backward compat
        stemmer = "lemmatize" if lemmatize else "none"
    raw = [strip_noise(str(t)) for t in texts]
    if numbers:
        raw = [replace_numbers(t) for t in raw]
    proper = find_proper_nouns(raw, lang=lang, min_count=entity_min_count) if entities else set()

    tokenized = [_tokenize_one(t, lang=lang, proper=proper, min_len=min_len) for t in raw]
    if stemmer != "none":
        tokenized = [normalize_tokens(toks, lang=lang, stemmer=stemmer) for toks in tokenized]
    if bigrams and bigrams > 0:
        tokenized = merge_bigrams(tokenized, threshold=bigrams,
                                  min_count=max(min_df, 5) if min_df >= 1 else 5)
    filtered, _ = filter_by_df(tokenized, min_df=min_df, max_df=max_df,
                               max_features=max_features)
    return filtered


def merge_bigrams(tokenized, threshold=0.5, min_count=5):
    """Merge adjacent token pairs whose NPMI >= threshold (and count >= min_count) into
    one ``a_b`` token (collocations: named entities, fixed phrases)."""
    import math
    from collections import Counter
    min_count = max(int(min_count), 2)
    uni, bi = Counter(), Counter()
    for toks in tokenized:
        uni.update(toks); bi.update(zip(toks, toks[1:]))
    n = max(sum(uni.values()), 1)
    keep = {}
    for (a, b), c in bi.items():
        if c < min_count or a == b:
            continue
        pab = c / n
        npmi = math.log(pab / (uni[a] / n * uni[b] / n)) / -math.log(pab)
        if npmi >= threshold:
            keep[(a, b)] = npmi
    out = []
    for toks in tokenized:
        res, i = [], 0
        while i < len(toks):
            if i + 1 < len(toks) and (toks[i], toks[i + 1]) in keep and not (
                    i + 2 < len(toks) and keep.get((toks[i + 1], toks[i + 2]), -1) > keep[(toks[i], toks[i + 1])]):
                res.append(toks[i] + "_" + toks[i + 1]); i += 2
            else:
                res.append(toks[i]); i += 1
        out.append(res)
    return out
