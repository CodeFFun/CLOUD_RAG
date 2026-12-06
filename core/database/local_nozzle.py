import json

class LocalNozzle():
    ecosystem="local"
    def __init__(self, path="dummy_data/corpus.json"):
        self.docs = {d["doc_id"]: d for d in json.load(open(path))}

    def list_documents(self):
        return [DocRef(id=d["doc_id"], title=d["title"]) for d in self.docs.values()]

    def fetch_text(self, doc):
        return open(self.docs[doc.id]["path"]).read()

    def list_permissions(self,doc):
        return [parse_grant(a) for a in self.docs[doc.id]["allowed"]]