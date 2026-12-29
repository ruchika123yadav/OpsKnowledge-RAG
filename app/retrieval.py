"""Document ingestion and cosine search in an actual Chroma collection."""
from pathlib import Path
from uuid import uuid4
import re
import chromadb
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from langchain_core.documents import Document

STOP = {"the","and","for","how","what","is","to","you","do","a","an"}

def load_documents(directory: Path) -> list[Document]:
    result = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() == ".pdf":
            pages = [(idx+1, page.extract_text() or "") for idx,page in enumerate(PdfReader(path).pages)]
        elif path.suffix.lower() in {".md", ".txt"}:
            pages = [(None, path.read_text(encoding="utf-8"))]
        else:
            continue
        for page,text in pages:
            words = text.split()
            for start in range(0,len(words),100):
                chunk = " ".join(words[max(0,start-20):start+100])
                if chunk.strip():
                    result.append(Document(page_content=chunk,metadata={
                        "source":str(path.relative_to(directory)), "page": page or 0,
                        "chunk":start//100+1}))
    if not result:
        raise ValueError("No readable documents found")
    return result

class SearchIndex:
    def __init__(self, docs, semantic=False):
        self.docs=docs
        self.semantic=semantic
        self.client=chromadb.EphemeralClient()
        self.collection=self.client.create_collection("runbooks-"+uuid4().hex,
            embedding_function=None,metadata={"hnsw:space":"cosine"})
        texts=[d.page_content for d in docs]
        if semantic:
            # Chroma's optional open MiniLM ONNX model downloads on first run.
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
            self.encoder=DefaultEmbeddingFunction()
            vectors=self.encoder(texts)
        else:
            self.encoder=TfidfVectorizer(stop_words="english",ngram_range=(1,2),sublinear_tf=True)
            vectors=self.encoder.fit_transform(texts).toarray()
        self.collection.add(ids=[str(i) for i in range(len(docs))],documents=texts,
            metadatas=[d.metadata for d in docs],embeddings=vectors.tolist() if hasattr(vectors,"tolist") else vectors)
    def search(self, question, k=3):
        if self.semantic:
            vec=self.encoder([question])
        else:
            vec=self.encoder.transform([question]).toarray()
        hits=self.collection.query(query_embeddings=vec.tolist() if hasattr(vec,"tolist") else vec,
            n_results=min(k,len(self.docs)),include=["documents","metadatas","distances"])
        answers=[]
        for text,meta,distance in zip(hits["documents"][0],hits["metadatas"][0],hits["distances"][0]):
            score=round(max(0,1-float(distance)),4)
            if score < (0.31 if self.semantic else 0.08):
                continue
            answers.append({"id":f"S{len(answers)+1}","text":text,"score":score,**meta})
        return answers

def extract_answer(question, sources):
    terms=set(re.findall(r"[a-z0-9]+",question.lower()))-STOP
    ranked=[]
    for hit in sources:
        # Prefer sentences with query vocabulary; keep the source reference.
        for sentence in re.split(r"(?<=[.!?])\s+",hit["text"]):
            overlap=len(terms & set(re.findall(r"[a-z0-9]+",sentence.lower())))
            if overlap:
                ranked.append((overlap,hit["score"],sentence,hit["id"]))
    ranked.sort(reverse=True)
    return " ".join(f"{s} [{i}]" for _,_,s,i in ranked[:2]) or "Not enough evidence in the indexed runbooks."
