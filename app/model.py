from pathlib import Path
import joblib,pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,precision_score,recall_score,f1_score,brier_score_loss,confusion_matrix

MODEL_PATH=Path(__file__).resolve().parent.parent/"recovery_model.joblib"
FEATURES=["amount","payment_method","failure_code","previous_attempts","previous_success_rate","customer_tenure_days","retry_count"]
CAT=["payment_method","failure_code"]; NUM=[x for x in FEATURES if x not in CAT]

def train(df,class_weight=None):
    prep=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),CAT),("num",StandardScaler(),NUM)])
    pipe=Pipeline([("prep",prep),("model",LogisticRegression(max_iter=1200,class_weight=class_weight))])
    pipe.fit(df[FEATURES],df["label_recovered"]); return pipe

def save(model): joblib.dump(model,MODEL_PATH)
def load(): return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
def predict(model,row):
    return float(model.predict_proba(pd.DataFrame([row])[FEATURES])[0,1])

def classification_metrics(labels,probabilities):
    labels=np.asarray(labels); probabilities=np.asarray(probabilities); predictions=(probabilities>=.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(labels,predictions,labels=[0,1]).ravel()
    return {"roc_auc":round(float(roc_auc_score(labels,probabilities)),4),
            "precision":round(float(precision_score(labels,predictions,zero_division=0)),4),
            "recall":round(float(recall_score(labels,predictions,zero_division=0)),4),
            "f1":round(float(f1_score(labels,predictions,zero_division=0)),4),
            "brier_score":round(float(brier_score_loss(labels,probabilities)),4),
            "confusion_matrix":{"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}}

def metrics(model,df):
    return classification_metrics(df["label_recovered"],model.predict_proba(df[FEATURES])[:,1])
