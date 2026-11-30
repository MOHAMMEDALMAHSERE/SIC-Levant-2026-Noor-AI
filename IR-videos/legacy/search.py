class SemanticSearch:
    def __init__(self, signs):
        from sentence_transformers import SentenceTransformer
        self.model=SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        self.labels=[]; phrases=[]
        for sign,data in signs.items():
            for phrase in sorted(set([sign,data.get('meaning','')]+data.get('phrases',[]))):
                if phrase.strip(): phrases.append(phrase); self.labels.append(sign)
        self.embeddings=self.model.encode(phrases,convert_to_tensor=True,normalize_embeddings=True)
    def search(self,text,threshold=.85,margin=.04):
        v=self.model.encode(text,convert_to_tensor=True,normalize_embeddings=True)
        scores=(self.embeddings @ v).tolist(); best={}
        for label,score in zip(self.labels,scores): best[label]=max(score,best.get(label,-1))
        ranked=sorted(best.items(),key=lambda x:x[1],reverse=True)
        if not ranked or ranked[0][1]<threshold or (len(ranked)>1 and ranked[0][1]-ranked[1][1]<margin): return None
        return ranked[0]
