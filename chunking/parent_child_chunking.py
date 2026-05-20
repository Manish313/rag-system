from langchain_text_splitters import RecursiveCharacterTextSplitter
import uuid

def split_parent_child(text: str):
    results = []

    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200
    )

    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=100
    )

    parents = parent_splitter.split_text(text)

    for parent_text in parents:
        parent_id = str(uuid.uuid4())

        children = child_splitter.split_text(parent_text)

        for child in children:
            results.append({
                "text": child,
                "metadata": {
                    "parent_id": parent_id,
                    "parent_text": parent_text
                }
            })

    return results