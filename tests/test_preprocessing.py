from todds.preprocessing import (clean_text, find_proper_nouns, preprocess,
                                 replace_numbers, tokenize)


def test_clean_text_removes_urls_and_emojis():
    s = clean_text("Check https://example.com/page 😀 ok? mail me a@b.co")
    assert "http" not in s and "😀" not in s and "@" not in s


def test_tokenize_filters_stopwords_and_short():
    toks = tokenize("The quick brown fox is in the house", lang="en")
    assert "the" not in toks and "is" not in toks
    assert "quick" in toks and "brown" in toks


def test_preprocess_df_filter():
    texts = (["apple banana apple"] * 10) + (["zebra yak"] * 1) + (["apple banana cherry"] * 5)
    out = preprocess(texts, lang="en", min_df=2, max_df=0.95)
    vocab = {t for toks in out for t in toks}
    assert "zebra" not in vocab          # df=1 < min_df
    assert "apple" in vocab


def test_preprocess_length_alignment():
    texts = ["one two three", "", "four five six seven"]
    out = preprocess(texts, lang="en", min_df=1, max_df=1.0)
    assert len(out) == 3


def test_replace_numbers_canonical():
    assert "num:15000" in replace_numbers("15 000 morts")
    assert "num:15000" in replace_numbers("15k morts")
    assert "num:15000" in replace_numbers("15,000 morts")
    assert "num:1.5e+06" in replace_numbers("1,5 million de morts")
    assert "num:2023" in replace_numbers("en 2023")


def test_replace_numbers_bucket_links_close_values():
    a = replace_numbers("15 000 morts")   # num~1.5e+04
    b = replace_numbers("15 200 morts")   # num~1.5e+04  (2 sig digits)
    c = replace_numbers("15k")            # num~1.5e+04
    tok = lambda s: [t for t in s.split() if t.startswith("num~")]
    assert tok(a) == tok(b) == tok(c) == ["num~:1.5e+04"]
    # far values get different buckets
    d = replace_numbers("90 000 morts")
    assert tok(d) != tok(a)


def test_find_proper_nouns_and_acronyms():
    texts = ["Apple a annoncé un produit. Apple domine. Apple encore. The FBI et la NASA enquêtent. "
             "the produit is good. apple pie recipe"]
    proper = find_proper_nouns(texts, lang="en", maj_ratio=0.6)
    assert "apple" in proper          # mostly capitalized
    assert "fbi" in proper and "nasa" in proper   # acronyms
    assert "the" not in proper        # stopword / sentence-initial
    assert "product" not in proper


def test_preprocess_numbers_entities():
    texts = ["15 000 morts à Paris", "la NASA a lancé 3 fusées en 2023", "Paris encore"]
    out = preprocess(texts, lang="en", min_df=1, max_df=1.0, stemmer="none",
                     numbers=True, entities=True, entity_min_count=2)
    flat = {t for toks in out for t in toks}
    assert "num:15000" in flat and "num~:1.5e+04" in flat
    assert "ent:paris" in flat and "ent:nasa" in flat
    assert "num:2023" in flat


def test_merge_bigrams_joins_collocations_only():
    from todds.preprocessing import merge_bigrams
    docs = [["hong", "kong", "election", "result"]] * 6 + [["election", "poll", "result", "vote"]] * 6 \
        + [["result", "hong"], ["kong", "vote"]]
    out = merge_bigrams(docs, threshold=0.5, min_count=5)
    assert out[0][0] == "hong_kong" and "election" in out[0]
    assert out[-1] == ["kong", "vote"] and out[-2] == ["result", "hong"]
