"""Small, authored coaching corpus; local sparse embeddings plus optional dense provider."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS=[
 ('vision','Vision and map awareness','Ward safely before objectives. Track missing opponents and review deaths near unwarded areas. Vision scores alone cannot establish good decisions.'),
 ('farm','Farming and wave management','Compare CS at 15 minutes across wins and losses. Review missed last hits, recall timing, wave management and gold differences. Do not infer causation from the difference.'),
 ('objectives','Objective preparation','Before an objective, review lane priority, teammate positioning, vision and recall timing. Objective timing is not measured by this model; inspect replays rather than infer objective control from the snapshot.'),
 ('comeback','Playing from behind','When playing from behind in gold or experience, avoid isolated fights, collect safe resources and look for favorable trades. A win probability is not a guarantee.'),
 ('prediction','Interpreting win probability','The model estimates team win probability from team gold, experience, CS and kill differences at minute 15. Each game is modeled once from Blue side. No objective totals or post-minute-15 stats are predictors. Check the dataset source and holdout metrics.'),
 ('review','Review practice and causality','Compare similar situations, roles and patches. Inspect replays to verify explanations; correlations cannot prove that changing one feature will increase victories.'),
 ('laning','Early laning fundamentals','Review CS, experience and gold at 15 minutes. Recall timing, wave states and matchup context can explain differences; do not treat the snapshot as the full game.'),
 ('sample','Sample size and uncertainty','Report counts for each group. Small samples and changing opponents introduce uncertainty; avoid treating win rate as an independent causal estimate.')
]

class Knowledge:
    def __init__(self, embed=None):
        self.embed=embed
        self.texts=[title+' '+body for _,title,body in DOCS]
        if embed:
            self.vectors=embed(self.texts)
        else:
            self.vectorizer=TfidfVectorizer(ngram_range=(1,2),stop_words='english')
            self.vectors=self.vectorizer.fit_transform(self.texts)
    def search(self, query, k=3):
        q=self.embed([query]) if self.embed else self.vectorizer.transform([query])
        scores=cosine_similarity(q,self.vectors)[0]
        order=np.argsort(-scores,kind='stable')[:k]
        return [{'id':DOCS[i][0],'title':DOCS[i][1],'text':DOCS[i][2],'score':round(float(scores[i]),4)}
                for i in order if scores[i]>.01]
