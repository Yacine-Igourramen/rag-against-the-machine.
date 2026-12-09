from locate_files import list_files
from validation import MinimalSource
import json
from pydantic import BaseModel
from pathlib import Path
import fire
from model import LLM_Model, torch
import math
from tqdm import tqdm

class Data(BaseModel):
    data: str
    path: str
    length: int


def chunk(max_chunk_size=2000):
    separators = ['\n\n', '\n', ' ', '']
    py, mark = list_files()
    chunks = []
    data = []
    files = py + mark
    for path in files:
        with open(path, "r") as f:
            content = f.read()

        portions = [(0, len(content))]
        for sep in separators:
            next_p = []
            for s, e in portions:
                if e - s <= max_chunk_size:
                    next_p.append((s, e))
                else:
                    while True:
                        if sep == '':
                            tmp = s
                            for i in range(s+1, e+1):
                                next_p.append((tmp, i))
                                tmp = i
                            break
                        split = content.find(sep, s, e)
                        if split == -1:
                            next_p.append((s, e))
                            break
                        next_p.append((s, split+len(sep)))
                        s = split+len(sep)

            portions = next_p
        new_p = []
        start = portions[0][0]
        end = portions[0][1]

        for s, e in portions[1:]:
            if e - start > max_chunk_size:
                new_p.append((start, end))
                start = s
                end = e
            else:
                end = e
        new_p.append((start, end))

        for i, j in new_p:
            chunks.append(MinimalSource(file_path=path, first_character_index=i, last_character_index=j-1))
            data.append(Data(data=content[i: j], path=path, length=j-i))

    index_path = Path("data/processed/index.json")
    data_path = Path("data/processed/data.json")
    # Create the directory hierarchy
    index_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.parent.mkdir(parents=True, exist_ok=True)

    with index_path.open("w") as f:
        json.dump([chunk.model_dump() for chunk in chunks], f, indent=4)
    with data_path.open("w") as f:
        json.dump([item.model_dump() for item in data], f, indent=4)


def idf(q, documents):
    count = 0
    for doc in tqdm(documents, desc="documenting", unit="doc"):
        if torch.count_nonzero(doc["data"] == q).item() > 0:
            count += 1
    result = 1 + ((len(documents) - count + 0.5) / (count + 0.5))

    return math.log(result)


def second_part(document, frequency, k, b, avg_doc_len):
    return (frequency * (k + 1)) / (frequency + k * ((1 - b) + (b * (len(document["data"])/avg_doc_len))))


def BM25(query, documents):
    average = sum([len(x["data"]) for x in documents]) / len(documents)
    query = {
        q: idf(q, documents)
        for q in tqdm(query, desc="quering", unit="q")
    }
    for d in tqdm(documents, desc="Searching", unit="doc"):
        bm = 0
        for q, id in query.items():
            fre = torch.count_nonzero(d["data"] == q).item()
            bm += id * second_part(d, fre, 1, 0.75, average)
        d["score"] = bm



def search(query="", k=5):
    model = LLM_Model()
    traversable = []
    data_path = Path("data/processed/data.json")
    with open(data_path, "r") as f:
        data = json.load(f)
    for i in data:
        traversable.append({"data":model.encode(i["data"]).squeeze(0)})
    BM25(model.encode(query).squeeze(0), traversable)
    top = sorted(traversable, key=lambda x: x["score"], reverse=True)
    for i in top[:k]:
        print(f"\nchunk = {model.decode(i["data"])}\n")

    


if __name__ == "__main__":
    fire.Fire({
        "index":chunk,
        "search":search
    })