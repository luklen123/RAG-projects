import re
from collections.abc import Callable

from rag.models import Chunk



def chunk_text(text: str, doc_name: str, count_tokens: Callable[[str], int], max_tokens: int, overlap: int) -> list[Chunk]:
    if overlap >= max_tokens:
        raise ValueError("Overlap must be smaller than max_tokens.")

    pattern = r'(?<=[\.\!\?])\s+'
    sentences = re.split(pattern, text)

    fragments = []
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if count_tokens(sentence) > max_tokens:
            words = sentence.split()
            fragments.extend(words)
        else:
            fragments.append(sentence)

    tokens = [count_tokens(f) for f in fragments]

    chunk = ""
    chunk_tokens = 0
    chunk_start = 0
    new_fragment = False

    chunk_id = 0
    chunks = []
    for i, fragment in enumerate(fragments):
        if chunk_tokens + tokens[i] > max_tokens and new_fragment:
            chunks.append(Chunk(doc_name, chunk_id, chunk.strip()))
            chunk_id += 1

            idx = i - 1
            overlap_tokens = 0
            while idx >= chunk_start and overlap_tokens + tokens[idx] <= overlap:
                overlap_tokens += tokens[idx]
                idx -= 1
            start = idx + 1

            while start < i and overlap_tokens + tokens[i] > max_tokens:
                overlap_tokens -= tokens[start]
                start += 1

            chunk = " ".join(fragments[start:i])
            chunk_tokens = overlap_tokens
            chunk_start = start
            new_fragment = False

        chunk += " " + fragment
        chunk_tokens += tokens[i]
        new_fragment = True

    if new_fragment:                                              
        chunks.append(Chunk(doc_name, chunk_id, chunk.strip()))

    return chunks