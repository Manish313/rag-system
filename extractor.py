import fitz  # PyMuPDF

def extract_text(file_path: str) -> str:
    if file_path.endswith(".pdf"):
        return extract_pdf(file_path)
    elif file_path.endswith(".txt"):
        return open(file_path).read()
    else:
        raise ValueError("Unsupported file type")

def extract_pdf(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    pages = []

    for page in doc:
        blocks = page.get_text("blocks")
        blocks = sorted(blocks, key=lambda b: (b[1], b[0]))

        text = "\n".join(block[4] for block in blocks if block[4].strip())
        pages.append(text)

    return "\n\n".join(pages)