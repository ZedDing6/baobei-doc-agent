from document_agent.pipeline import build_chain, chunks, retrieve


def test_exception_and_citation_survive():
    docs = chunks("等待期30天。疾病住院不赔，但意外住院不受等待期限制。\n\n其他规定", "policy")
    prompt = build_chain(docs, lambda value: value).invoke("等待期意外住院")
    assert "但意外住院不受等待期限制" in prompt
    assert "[policy#0]" in prompt


def test_empty_text():
    assert chunks(" \n\n ", "empty") == []
    assert retrieve([], "问题") == []


def test_retrieval():
    docs = chunks("apple\n\nbanana\n\ncarrot", "test")
    assert retrieve(docs, "banana", 1)[0].page_content == "banana"


def test_chinese_retrieval_and_source():
    docs = chunks("疾病住院规则\n\n意外住院不受等待期限制", "条款")
    selected = retrieve(docs, "意外", 1)
    assert selected[0].metadata == {"source": "条款", "chunk": 1}


def test_utf8_file(tmp_path):
    from document_agent.pipeline import load_text
    path = tmp_path / "条款.md"
    path.write_text("意外住院\n\n审核条件", encoding="utf-8")
    docs = load_text(path)
    assert len(docs) == 2
    assert docs[1].page_content == "审核条件"


def test_long_paragraph_keeps_all_content_with_bounded_chunks():
    text = "a" * 3900 + "EXCEPTION" + "b" * 5000
    docs = chunks(text, "long")
    assert all(len(doc.page_content) <= 4000 for doc in docs)
    restored = docs[0].page_content + "".join(doc.page_content[200:] for doc in docs[1:])
    assert restored == text
    assert docs[-1].metadata["chunk"] == len(docs) - 1


def test_bom_only_is_empty():
    assert chunks("\ufeff \n", "bom") == []
