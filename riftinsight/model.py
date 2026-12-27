"""One Blue-perspective observation per game; chronological, train-only fitting."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score, log_loss
from .data import connect, FEATURES

def scores(y,p):
    return {'roc_auc':round(float(roc_auc_score(y,p)),4),
            'brier':round(float(brier_score_loss(y,p)),4),
            'accuracy':round(float(accuracy_score(y,p>=.5)),4),
            'log_loss':round(float(log_loss(y,p,labels=[0,1])),4)}

class WinModel:
    def __init__(self,path):
        with connect(path) as db:
            rows=list(db.execute('SELECT played_on,'+','.join(FEATURES)+',blue_win FROM games ORDER BY played_on,match_id'))
        dates=sorted({r[0] for r in rows})
        a,b=dates[int(len(dates)*.6)],dates[int(len(dates)*.8)]
        groups=[[r for r in rows if r[0]<a],[r for r in rows if a<=r[0]<b],[r for r in rows if r[0]>=b]]
        def xy(group):
            x=np.array([list(r)[1:-1] for r in group],dtype=float)
            y=np.array([r[-1] for r in group],dtype=int)
            if len(set(y))<2: raise ValueError('Each temporal split must contain both outcomes')
            return x,y
        (xtr,ytr),(xval,yval),(xte,yte)=map(xy,groups)
        candidates=[]
        for c in (.01,.1,1.,10.):
            model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=1000,random_state=42))
            model.fit(xtr,ytr)
            candidates.append((float(log_loss(yval,model.predict_proba(xval)[:,1])),c,model))
        _,c,self.pipeline=min(candidates,key=lambda item:item[0])
        p=self.pipeline.predict_proba(xte)[:,1]
        prior=float(ytr.mean())
        self.metrics={'unit':'one Blue-side outcome per game',
                      'split':{'train':len(ytr),'validation':len(yval),'test':len(yte),'validation_start':a,'test_start':b},
                      'chosen_C':c,'validation_log_loss':{str(v):round(loss,8) for loss,v,_ in candidates},
                      'model':scores(yte,p),'baseline':scores(yte,np.full(len(yte),prior)),
                      'train_win_rate':round(prior,4),'features':list(FEATURES)}
    def predict(self,snapshot):
        """Convert selected player's team-relative features to Blue perspective.
        All participants on a team receive the same probability; opposite sides sum to one.
        """
        side=snapshot['side']
        if side not in ('Blue','Red'): raise ValueError('Invalid side')
        values=np.array([[float(snapshot[k]) for k in FEATURES]])
        if not np.isfinite(values).all() or np.abs(values).max()>100000: raise ValueError('Invalid features')
        if side=='Red': values=-values
        p=float(self.pipeline.predict_proba(values)[0,1])
        return p if side=='Blue' else 1-p
