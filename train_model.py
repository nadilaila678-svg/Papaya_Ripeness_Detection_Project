from pathlib import Path
import numpy as np, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"models"
OUT.mkdir(exist_ok=True)
LABELS=["Mentah","Matang","Terlalu matang"]

# Profil HSV sintetis untuk prototipe pepaya.
# Data ini bukan foto nyata dan perlu diganti/ditambah dataset foto berlabel.
PROFILE={
 "Mentah":[48,150,145,11,30,28,.72,.08,.03,.03],
 "Matang":[23,175,205,10,28,25,.08,.62,.12,.04],
 "Terlalu matang":[14,135,145,14,38,40,.03,.25,.22,.30],
}

def make_data(seed=42, samples=700):
    rng=np.random.default_rng(seed); X=[]; y=[]
    for label,center in PROFILE.items():
        for _ in range(samples):
            r=np.array(center,dtype=float)
            r[:6]+=rng.normal(0,[5,16,18,3,8,9])
            r[6:]+=rng.normal(0,.055,4)
            r[:6]=np.clip(r[:6],[0,0,0,0,0,0],[179,255,255,90,120,120])
            r[6:]=np.clip(r[6:],0,1)
            r[6:]/=max(r[6:].sum(),1e-9)
            X.append(r); y.append(label)
    return np.array(X),np.array(y)

if __name__=="__main__":
    X,y=make_data()
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    model=RandomForestClassifier(n_estimators=300,max_depth=12,random_state=42,class_weight="balanced")
    model.fit(Xtr,ytr)
    score=model.score(Xte,yte)
    joblib.dump({"model":model,"fruit":"Pepaya","synthetic_validation_score":score},OUT/"pepaya.joblib")
    print(f"Model Pepaya tersimpan. Skor validasi data sintetis: {score:.3f}")
