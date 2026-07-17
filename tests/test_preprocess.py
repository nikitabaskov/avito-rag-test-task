"""Тесты препроцессинга (HTML-очистка, плейсхолдеры, лемматизация, chunking)."""

from src import html_clean, preprocess as pp


# --------------------------------------------------------------------------- #
# HTML clean
# --------------------------------------------------------------------------- #
def test_drops_input_and_img():
    html = '<p>Текст</p><input type="text"><img src="x.png"><p>Ещё</p>'
    out = html_clean.clean_html(html)
    assert "Текст" in out and "Ещё" in out
    assert "x.png" not in out


def test_keeps_spoiler_table_list_text():
    html = (
        '<div class="spoiler"><input type="checkbox">'
        '<div class="spoiler-text"><p>Скрытый заголовок</p></div>'
        '<div class="spoiler-content"><p>Скрытый ответ</p></div></div>'
        "<table><tr><td>Ячейка</td></tr></table>"
        "<ul><li>Пункт1</li><li>Пункт2</li></ul>"
    )
    out = html_clean.clean_html(html)
    for frag in ["Скрытый заголовок", "Скрытый ответ", "Ячейка", "Пункт1", "Пункт2"]:
        assert frag in out


def test_blocks_do_not_glue_words():
    out = html_clean.clean_html("<li>один</li><li>два</li>")
    assert "одиндва" not in out
    assert "один" in out and "два" in out


def test_sections_split_by_headings():
    html = "<p>Вступление</p><h2>Раздел А</h2><p>Текст А</p><headline><h1>Раздел Б</h1></headline><p>Текст Б</p>"
    secs = html_clean.parse_sections(html)
    headings = [h for h, _ in secs]
    assert None in headings
    assert "Раздел А" in headings
    assert "Раздел Б" in headings


def test_empty_html():
    assert html_clean.clean_html("") == ""
    assert html_clean.parse_sections("") == []


# --------------------------------------------------------------------------- #
# Плейсхолдеры
# --------------------------------------------------------------------------- #
def test_normalize_placeholders():
    out = pp.normalize_placeholders("сумма <MONEY> дата <DATE> id <ID>", "TOK")
    assert "<MONEY>" not in out and "<DATE>" not in out
    assert out.count("TOK") == 3


def test_placeholder_does_not_touch_lowercase_tags():
    # реальные HTML-теги строчные — регэксп по заглавным их не трогает
    out = pp.normalize_placeholders("<p>текст</p> <MONEY>", "TOK")
    assert "<p>" in out and "TOK" in out


def test_scan_placeholders_counts():
    counts = pp.scan_placeholders(["<MONEY> <MONEY>", "<DATE>"])
    assert counts["<MONEY>"] == 2 and counts["<DATE>"] == 1


# --------------------------------------------------------------------------- #
# Лемматизация
# --------------------------------------------------------------------------- #
def test_lemmatize_basic():
    assert pp.lemmatize_text("объявления возврата") == "объявление возврат"


def test_lemmatize_empty():
    assert pp.lemmatize_text("") == ""


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def test_chunk_short_body_single_chunk():
    secs = [(None, "короткий текст")]
    chunks = pp.build_chunks("T", secs, size=384, overlap=64)
    assert len(chunks) == 1
    assert chunks[0].text == "короткий текст"


def test_chunk_long_body_windows_with_overlap():
    text = " ".join(f"w{i}" for i in range(1000))
    chunks = pp.build_chunks("T", [("Заг", text)], size=384, overlap=64)
    assert len(chunks) > 1
    assert all(c.heading == "Заг" for c in chunks)
    # перекрытие: конец первого чанка встречается в начале второго
    first_last = chunks[0].text.split()[-1]
    assert first_last in chunks[1].text.split()


def test_build_article_doc_end_to_end():
    html = "<p>Вступление <MONEY></p><h2>Как сделать</h2><p>Шаг раз</p><img src=y>"
    doc = pp.build_article_doc(42, "Заголовок <DATE>", html, placeholder_token="tok")
    assert doc.article_id == 42
    assert "tok" in doc.title
    assert "tok" in doc.body_text  # <MONEY> нормализован
    assert "Как сделать" in doc.body_text
    assert "y" not in doc.body_text  # img выкинут
    assert any(c.heading == "Как сделать" for c in doc.chunks)


# --------------------------------------------------------------------------- #
# RRF fusion
# --------------------------------------------------------------------------- #
def test_scores_to_ranks():
    import numpy as np
    from src.fusion import scores_to_ranks

    scores = np.array([[0.1, 0.9, 0.5]])
    ranks = scores_to_ranks(scores)
    # 0.9 → rank1, 0.5 → rank2, 0.1 → rank3
    assert ranks.tolist() == [[3, 1, 2]]


def test_rrf_fuse_favors_consensus():
    import numpy as np
    from src.fusion import rrf_fuse

    # два ретривера согласны, что doc1 лучший
    a = np.array([[0.1, 0.9, 0.2]])
    b = np.array([[0.3, 0.8, 0.1]])
    fused = rrf_fuse([a, b], [1.0, 1.0], k=60, cutoff=None)
    assert int(np.argmax(fused[0])) == 1


def test_rrf_cutoff_zeroes_tail():
    import numpy as np
    from src.fusion import rrf_fuse

    scores = np.array([[0.9, 0.8, 0.7, 0.6]])
    fused = rrf_fuse([scores], [1.0], k=1, cutoff=2)
    # rank3,4 обрезаны → вклад 0
    assert fused[0, 2] == 0.0 and fused[0, 3] == 0.0
    assert fused[0, 0] > 0.0


# --------------------------------------------------------------------------- #
# CE-blend
# --------------------------------------------------------------------------- #
def test_ce_blend_lambda_extremes():
    import numpy as np
    from src.rerank import ce_blend_predict

    ids = np.array([10, 20, 30])
    top_idx = np.array([[0, 1, 2]])
    fus = np.array([[0.9, 0.5, 0.1]])   # fusion любит doc0
    ce = np.array([[0.1, 0.5, 0.9]])    # CE любит doc2
    # λ=0 → чистый fusion → doc0(id10) первый
    assert ce_blend_predict(ids, top_idx, fus, ce, 0.0, 3)[0][0] == 10
    # λ=1 → чистый CE → doc2(id30) первый
    assert ce_blend_predict(ids, top_idx, fus, ce, 1.0, 3)[0][0] == 30
