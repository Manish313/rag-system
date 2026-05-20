from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_recursive(text: str):
    text = text.replace("\r\n", "\n").strip()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " ", ""],
        length_function=len
    )

    return splitter.split_text(text)