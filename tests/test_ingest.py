from app.ingest import pdf_to_chunks, split_text


def test_split_respects_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = split_text(text, size=200, overlap=40)
    assert len(chunks) > 5
    assert all(len(c) <= 200 for c in chunks)
    # consecutive chunks share some text because of the overlap
    assert chunks[0][-20:].split()[-1] in chunks[1]


def test_long_sentence_is_hard_split():
    chunks = split_text("x" * 1000, size=300, overlap=50)
    assert all(len(c) <= 300 for c in chunks)


def test_pdf_chunks_keep_page_numbers(handbook_pdf):
    chunks = pdf_to_chunks(handbook_pdf, "handbook.pdf")
    assert {c.page for c in chunks} == {1, 2}
    assert any("24 days" in c.text for c in chunks if c.page == 1)
