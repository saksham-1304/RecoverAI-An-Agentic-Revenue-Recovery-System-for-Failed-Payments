from pathlib import Path
from time import perf_counter
import joblib,pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold,cross_validate
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score,precision_score,recall_score,f1_score,brier_score_loss,confusion_matrix
from sklearn.metrics import average_precision_score,precision_recall_curve
from xgboost import XGBClassifier

MODEL_PATH=Path(__file__).resolve().parent.parent/"recovery_model.joblib"
FEATURES=["amount","payment_method","failure_code","previous_attempts","previous_success_rate","customer_tenure_days","retry_count",
          "gateway","transaction_hour","day_of_week","merchant_category","customer_historical_failure_rate","gateway_failure_rate","time_since_last_failed_attempt"]
CAT=["payment_method","failure_code","gateway","merchant_category"]
NUM=[x for x in FEATURES if x not in CAT]

def build_pipeline(class_weight=None,model_type="logistic_regression"):
    prep=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),CAT),("num",StandardScaler(),NUM)])
    if model_type=="decision_tree":
        estimator=DecisionTreeClassifier(max_depth=7,min_samples_leaf=20,random_state=17,class_weight=class_weight)
    elif model_type=="random_forest":
        estimator=RandomForestClassifier(n_estimators=150,max_depth=10,min_samples_leaf=10,random_state=17,n_jobs=1,class_weight=class_weight)
    elif model_type=="gradient_boosting":
        estimator=GradientBoostingClassifier(n_estimators=100,max_depth=2,min_samples_leaf=10,random_state=17)
    elif model_type=="xgboost":
        estimator=XGBClassifier(n_estimators=150,max_depth=4,learning_rate=.05,subsample=.9,
                                colsample_bytree=.9,reg_lambda=1,objective="binary:logistic",
                                eval_metric="logloss",tree_method="hist",n_jobs=1,random_state=17)
    elif model_type=="dummy":
        estimator=DummyClassifier(strategy="prior")
    else:
        estimator=LogisticRegression(max_iter=1200,class_weight=class_weight)
    return Pipeline([("prep",prep),("model",estimator)])

def train(df,class_weight=None,model_type="logistic_regression"):
    pipe=build_pipeline(class_weight,model_type)
    pipe.fit(df[FEATURES],df["label_recovered"]); return pipe

def save(model): joblib.dump(model,MODEL_PATH)
def load():
    if not MODEL_PATH.exists():
        return None
    model=joblib.load(MODEL_PATH)
    if list(getattr(model,"feature_names_in_",[])) != FEATURES:
        return None
    return model
def predict(model,row):
    combined=dict(row)
    combined.update(combined.get("metadata",{}))
    return float(model.predict_proba(pd.DataFrame([combined])[FEATURES])[0,1])

def classification_metrics(labels,probabilities,threshold=.5):
    labels=np.asarray(labels); probabilities=np.asarray(probabilities)
    predictions=(probabilities>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(labels,predictions,labels=[0,1]).ravel()
    return {"roc_auc":round(float(roc_auc_score(labels,probabilities)),4),
            "pr_auc":round(float(average_precision_score(labels,probabilities)),4),
            "precision":round(float(precision_score(labels,predictions,zero_division=0)),4),
            "recall":round(float(recall_score(labels,predictions,zero_division=0)),4),
            "f1":round(float(f1_score(labels,predictions,zero_division=0)),4),
            "brier_score":round(float(brier_score_loss(labels,probabilities)),4),
            "confusion_matrix":{"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}}

def metrics(model,df):
    return classification_metrics(df["label_recovered"],model.predict_proba(df[FEATURES])[:,1])

def benchmark_models(train_df,test_df):
    names=("logistic_regression","decision_tree","random_forest","gradient_boosting","xgboost","dummy")
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=17)
    output={}
    for name in names:
        model=build_pipeline(model_type=name)
        fit_start=perf_counter()
        model.fit(train_df[FEATURES],train_df["label_recovered"])
        fit_seconds=perf_counter()-fit_start
        inference_start=perf_counter()
        probabilities=model.predict_proba(test_df[FEATURES])[:,1]
        inference_ms_per_row=(perf_counter()-inference_start)*1000/max(1,len(test_df))
        metrics=classification_metrics(test_df["label_recovered"],probabilities)
        metrics["pr_auc"]=round(float(average_precision_score(test_df["label_recovered"],probabilities)),4)
        scores=cross_validate(model,train_df[FEATURES],train_df["label_recovered"],cv=cv,
                              scoring={"roc_auc":"roc_auc","pr_auc":"average_precision","f1":"f1",
                                       "precision":"precision","recall":"recall","brier":"neg_brier_score"},
                              n_jobs=1)
        output[name]={**metrics,"cv":{
            "roc_auc":{"mean":round(float(scores["test_roc_auc"].mean()),4),"std":round(float(scores["test_roc_auc"].std(ddof=1)),4)},
            "pr_auc":{"mean":round(float(scores["test_pr_auc"].mean()),4),"std":round(float(scores["test_pr_auc"].std(ddof=1)),4)},
            "f1":{"mean":round(float(scores["test_f1"].mean()),4),"std":round(float(scores["test_f1"].std(ddof=1)),4)},
            "precision":{"mean":round(float(scores["test_precision"].mean()),4),"std":round(float(scores["test_precision"].std(ddof=1)),4)},
            "recall":{"mean":round(float(scores["test_recall"].mean()),4),"std":round(float(scores["test_recall"].std(ddof=1)),4)},
            "brier_score":{"mean":round(float((-scores["test_brier"]).mean()),4),"std":round(float((-scores["test_brier"]).std(ddof=1)),4)},
        },"training_time_seconds":round(fit_seconds,6),
          "inference_time_ms_per_row":round(inference_ms_per_row,6)}
    return output

def calibration_summary(labels,probabilities,n_bins=10):
    labels=np.asarray(labels,dtype=int); probabilities=np.asarray(probabilities,dtype=float)
    edges=np.linspace(0,1,n_bins+1); bins=[]
    for lower,upper in zip(edges[:-1],edges[1:]):
        mask=(probabilities>=lower)&(probabilities<(upper if upper<1 else upper+1))
        if mask.any():
            bins.append({"lower":round(float(lower),2),"upper":round(float(upper),2),
                         "count":int(mask.sum()),"mean_probability":round(float(probabilities[mask].mean()),4),
                         "observed_rate":round(float(labels[mask].mean()),4)})
    threshold_metrics=[]
    for threshold in (.3,.4,.5,.6,.7,.8):
        predicted=(probabilities>=threshold).astype(int)
        tn,fp,fn,tp=confusion_matrix(labels,predicted,labels=[0,1]).ravel()
        threshold_metrics.append({"threshold":threshold,
                                  "precision":round(float(precision_score(labels,predicted,zero_division=0)),4),
                                  "recall":round(float(recall_score(labels,predicted,zero_division=0)),4),
                                  "f1":round(float(f1_score(labels,predicted,zero_division=0)),4),
                                  "confusion_matrix":{"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}})
    expected_error=sum(item["count"]*abs(item["mean_probability"]-item["observed_rate"]) for item in bins)/max(1,len(labels))
    return {"bins":bins,"expected_calibration_error":round(float(expected_error),4),
            "threshold_metrics":threshold_metrics}

def precision_recall_summary(labels,probabilities,max_points=101):
    precision,recall,thresholds=precision_recall_curve(labels,probabilities)
    indices=np.linspace(0,len(precision)-1,min(max_points,len(precision)),dtype=int)
    return {"points":[{"recall":round(float(recall[index]),4),
                       "precision":round(float(precision[index]),4)} for index in indices],
            "average_precision":round(float(average_precision_score(labels,probabilities)),4)}

def select_cost_sensitive_threshold(labels,probabilities,thresholds=None,fp_cost=1.0,fn_cost=2.0):
    labels=np.asarray(labels,dtype=int); probabilities=np.asarray(probabilities,dtype=float)
    if thresholds is None:
        thresholds=np.arange(.20,.801,.025)
    candidates=[]
    for threshold in thresholds:
        predictions=(probabilities>=threshold).astype(int)
        tn,fp,fn,tp=confusion_matrix(labels,predictions,labels=[0,1]).ravel()
        cost=(float(fp_cost)*fp+float(fn_cost)*fn)/max(1,len(labels))
        candidates.append({"threshold":round(float(threshold),3),"false_positive":int(fp),
                           "false_negative":int(fn),"mean_cost_units":round(cost,4)})
    selected=min(candidates,key=lambda item:(item["mean_cost_units"],abs(item["threshold"]-.5)))
    return {"selected_threshold":selected["threshold"],"false_positive_cost_units":float(fp_cost),
            "false_negative_cost_units":float(fn_cost),"objective":"minimum validation mean weighted classification cost",
            "selected_validation_cost_units":selected["mean_cost_units"],"validation_curve":candidates}

def bootstrap_metric_intervals(labels,probabilities,n_bootstrap=500,seed=17):
    labels=np.asarray(labels,dtype=int); probabilities=np.asarray(probabilities,dtype=float)
    class_indices={label:np.flatnonzero(labels==label) for label in (0,1)}
    if any(len(indices)==0 for indices in class_indices.values()):
        raise ValueError("Both classes are required for stratified bootstrap intervals")
    rng=np.random.default_rng(seed); samples={"roc_auc":[],"f1":[],"brier_score":[]}
    for _ in range(n_bootstrap):
        indices=np.concatenate([rng.choice(class_indices[label],size=len(class_indices[label]),replace=True)
                                for label in (0,1)])
        rng.shuffle(indices); y=labels[indices]; p=probabilities[indices]
        samples["roc_auc"].append(float(roc_auc_score(y,p)))
        samples["f1"].append(float(f1_score(y,p>=.5,zero_division=0)))
        samples["brier_score"].append(float(brier_score_loss(y,p)))
    return {metric:{"lower_95":round(float(np.percentile(values,2.5)),4),
                    "upper_95":round(float(np.percentile(values,97.5)),4)}
            for metric,values in samples.items()}

def permutation_feature_importance(model,test_df,n_repeats=10):
    result=permutation_importance(model,test_df[FEATURES],test_df["label_recovered"],scoring="roc_auc",
                                  n_repeats=n_repeats,random_state=17,n_jobs=1)
    return [{"feature":feature,"mean":round(float(mean),4),"std":round(float(std),4)}
            for feature,mean,std in sorted(zip(FEATURES,result.importances_mean,result.importances_std),
                                           key=lambda item:item[1],reverse=True)]

def logistic_coefficient_summary(model,top_n=15):
    if not isinstance(model,Pipeline) or not isinstance(model.named_steps["model"],LogisticRegression):
        return []
    names=model.named_steps["prep"].get_feature_names_out()
    coefficients=model.named_steps["model"].coef_[0]
    return [{"feature":str(name),"coefficient":round(float(coefficient),4)}
            for name,coefficient in sorted(zip(names,coefficients),
                                           key=lambda item:abs(item[1]),reverse=True)[:top_n]]

def explain_prediction(model,row,top_n=6):
    if not isinstance(model,Pipeline) or not isinstance(model.named_steps["model"],LogisticRegression):
        return {"method":"permutation_importance_only","contributions":[]}
    features=dict(row)
    features.update(features.get("metadata",{}))
    transformed=model.named_steps["prep"].transform(pd.DataFrame([features])[FEATURES])
    transformed=np.asarray(transformed.toarray() if hasattr(transformed,"toarray") else transformed)[0]
    estimator=model.named_steps["model"]
    contributions=transformed*estimator.coef_[0]
    names=model.named_steps["prep"].get_feature_names_out()
    ranked=sorted(zip(names,contributions),key=lambda item:abs(item[1]),reverse=True)[:top_n]
    return {
        "method":"logistic_regression_log_odds_contributions",
        "baseline_log_odds":round(float(estimator.intercept_[0]),4),
        "contributions":[{"feature":str(name),"direction":"increases" if value>0 else "decreases",
                          "log_odds_contribution":round(float(value),4)}
                         for name,value in ranked],
    }
