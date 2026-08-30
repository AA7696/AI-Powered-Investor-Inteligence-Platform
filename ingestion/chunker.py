"""Split markdown into chunks that carry their own context."""

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)


def chunk_markdown(markdown, company, year, source, chunk_size, chunk_overlap):
    """Split the markdown into chunks, each with a context line and metadata."""
    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "section")])
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )

    sections = header_splitter.split_text(markdown)
    docs = char_splitter.split_documents(sections)

    for doc in docs:
        # headings arrive as "**CONSOLIDATED STATEMENTS OF OPERATIONS**"
        section = doc.metadata.get("section", "").replace("*", "").strip()

        context_line = f"{company} Inc. {year} Form 10-K - {section}"
        doc.page_content = f"{context_line}\n\n{doc.page_content}"

        doc.metadata["company"] = company
        doc.metadata["year"] = year
        doc.metadata["source"] = source

    print(f"Section count: {len(sections)}")
    print(f"Document count: {len(docs)}")
    return docs
