from locate_files import list_files
from validation import MinimalSource, MinimalSearchResults, StudentSearchResults, MinimalAnswer, StudentSearchResultsAndAnswer
import json
from pydantic import BaseModel
from pathlib import Path
import fire
from model import LLM_Model, torch
import math
from tqdm import tqdm
from typing import List

class Data(BaseModel):
    data: str
    path: str
    length: int
    index: int


def chunk(max_chunk_size=2000):
    separators = ['\n\n', '\n', ' ', '']
    py, mark = list_files()
    chunks = []
    data = []
    files = py + mark
    a = 0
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
            data.append(Data(data=content[i: j], path=path, length=j-i, index=a))
            a+=1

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
    for doc in documents:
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
        for q in query
    }
    for d in documents:
        bm = 0
        for q, id in query.items():
            fre = torch.count_nonzero(d["data"] == q).item()
            bm += id * second_part(d, fre, k=1.8, b=0.5, avg_doc_len=average)
        d["score"] = bm


def search(query="", k=5):
    model = LLM_Model()
    traversable = []
    data_path = Path("data/processed/data.json")
    index_path = Path("data/processed/index.json")
    with open(data_path, "r") as f:
        data = json.load(f)
    with open(index_path, "r") as f:
        index = json.load(f)
    for i in data:
        traversable.append({"data":model.encode(i["data"]).squeeze(0), "index":i["index"]})
    BM25(model.encode(query).squeeze(0), traversable)
    top = sorted(traversable, key=lambda x: x["score"], reverse=True)
    returns = []
    for i in top[:k]:
        src = index[i["index"]]
        returns.append(MinimalSource(file_path=src["file_path"], first_character_index=src["first_character_index"], last_character_index=src["last_character_index"]))
    return returns


def search_dataset(dataset_path, save_directory, k=5):
    with open(dataset_path, "r") as f:
        questions = json.load(f)
    model = LLM_Model()
    lst = []
    data_path = Path("data/processed/data.json")
    index_path = Path("data/processed/index.json")
    with open(data_path, "r") as f:
        data = json.load(f)
    with open(index_path, "r") as f:
        index = json.load(f)
    objects = []
    for i in data:
        lst.append({"data":model.encode(i["data"]).squeeze(0), "index":i["index"]})
    for question in tqdm(questions["rag_questions"], desc="searching", unit="question"):
        traversable = lst.copy()
        BM25(model.encode(question["question"]).squeeze(0), traversable)
        top = sorted(traversable, key=lambda x: x["score"], reverse=True)
        returns = []
        for i in top[:k]:
            src = index[i["index"]]
            returns.append(MinimalSource(file_path=src["file_path"], first_character_index=src["first_character_index"], last_character_index=src["last_character_index"]))
        objects.append(MinimalSearchResults(question=question["question"], question_id=question["question_id"],retrieved_sources=returns))

    answer_path = Path(f"{save_directory}/dataset_docs_public.json")
    answer_path.parent.mkdir(parents=True, exist_ok=True)

    with open(answer_path, "w") as f:
        json.dump(StudentSearchResults(search_results=objects, k=k).model_dump(), fp=f, indent=4)


def answer(query="", k=5):
    model = LLM_Model()
    traversable = []
    data_path = Path("data/processed/data.json")
    index_path = Path("data/processed/index.json")
    with open(data_path, "r") as f:
        data = json.load(f)
    with open(index_path, "r") as f:
        index = json.load(f)
    for i in data:
        traversable.append({"data":model.encode(i["data"]).squeeze(0), "index":i["index"]})
    BM25(model.encode(query).squeeze(0), traversable)
    top = sorted(traversable, key=lambda x: x["score"], reverse=True)
    returns = []
    for i in top[:k]:
        src = index[i["index"]]
        returns.append(MinimalSource(file_path=src["file_path"], first_character_index=src["first_character_index"], last_character_index=src["last_character_index"]))
    return returns


def answer_dataset(dataset_path, save_directory, k=5):
    with open(dataset_path, "r") as f:
        questions = json.load(f)
    model = LLM_Model()
    lst = []
    data_path = Path("data/processed/data.json")
    index_path = Path("data/processed/index.json")
    with open(data_path, "r") as f:
        data = json.load(f)
    with open(index_path, "r") as f:
        index = json.load(f)
    objects = []
    for i in data:
        lst.append({"data":model.encode(i["data"]).squeeze(0), "index":i["index"]})
    for question in tqdm(questions["rag_questions"], desc="searching", unit="question"):
        traversable = lst.copy()
        tokens = model.encode(question["question"])
        BM25(tokens.squeeze(0), traversable)
        top = sorted(traversable, key=lambda x: x["score"], reverse=True)
        returns = []
        contexts = []
        for i in top[:k]:
            src = index[i["index"]]
            contexts.append(data[i["index"]]["data"])
            returns.append(MinimalSource(file_path=src["file_path"], first_character_index=src["first_character_index"], last_character_index=src["last_character_index"]))
        answer = model.generate(question, contexts)
        print(answer)
        objects.append(MinimalAnswer(question=question["question"], question_id=question["question_id"],retrieved_sources=returns, answer=answer))

    answer_path = Path(f"{save_directory}/dataset_docs_public.json")
    answer_path.parent.mkdir(parents=True, exist_ok=True)

    with open(answer_path, "w") as f:
        json.dump(StudentSearchResultsAndAnswer(search_results=objects, k=k).model_dump(), fp=f, indent=4)


if __name__ == "__main__":
    fire.Fire({
        "index":chunk,
        "search":search,
        "search_dataset":search_dataset,
        "answer":answer,
        "answer_dataset":answer_dataset
    })
