from .data_generator import generate
from .model import train,classification_metrics
from .planner import deterministic_plan
from .policy import authorize
from sklearn.model_selection import train_test_split
import numpy as np

def evaluate_seed(seed):
    df=generate(1000,seed=seed)
    train_df,test_df=train_test_split(df,test_size=.25,random_state=17,stratify=df.label_recovered)
    model=train(train_df)
    balanced_model=train(train_df,class_weight="balanced")
    probabilities=model.predict_proba(test_df[["amount","payment_method","failure_code","previous_attempts","previous_success_rate","customer_tenure_days","retry_count"]])[:,1]
    balanced_probabilities=balanced_model.predict_proba(test_df[["amount","payment_method","failure_code","previous_attempts","previous_success_rate","customer_tenure_days","retry_count"]])[:,1]
    model_metrics=classification_metrics(test_df.label_recovered,probabilities)
    balanced_metrics=classification_metrics(test_df.label_recovered,balanced_probabilities)
    training_prevalence=float(train_df.label_recovered.mean())
    baseline_probabilities=np.full(len(test_df),training_prevalence)
    baseline_metrics=classification_metrics(test_df.label_recovered,baseline_probabilities)

    proposals=[]; policy_results=[]
    for row,probability in zip(test_df.to_dict(orient="records"),probabilities):
        proposal=deterministic_plan(row,float(probability))
        proposals.append(proposal)
        policy_results.append(authorize(row,proposal,float(probability)))
    allowed=np.array([result["allowed"] for result in policy_results],dtype=bool)
    eligible_amount=float(test_df.loc[allowed,"amount"].sum())
    positive_label_amount=float(test_df.loc[allowed & (test_df.label_recovered==1),"amount"].sum())
    action_counts={action:sum(result["allowed"] and action==proposal["action"] for result,proposal in zip(policy_results,proposals)) for action in ("retry","payment_link","escalate")}
    return {"model_metrics":model_metrics,"balanced_metrics":balanced_metrics,"baseline_metrics":baseline_metrics,"train_rows":len(train_df),"test_rows":len(test_df),
            "training_prevalence":round(training_prevalence,4),"total_test_transaction_amount":round(float(test_df.amount.sum()),2),
            "eligible_cases":int(allowed.sum()),"policy_blocks":int((~allowed).sum()),"policy_allowed_actions":action_counts,
            "eligible_amount":round(eligible_amount,2),"eligible_positive_label_amount":round(positive_label_amount,2),
            "eligible_positive_label_amount_fraction":round(positive_label_amount/eligible_amount,4) if eligible_amount else 0}

def run():
    seeds=(101,102,103,104,105)
    results=[evaluate_seed(seed) for seed in seeds]
    primary=results[0]
    metrics=("roc_auc","precision","recall","f1","brier_score")
    repeated_summary={}
    for model_name,metrics_key in (("logistic_regression","model_metrics"),("class_weighted_logistic_regression","balanced_metrics"),("training_prevalence_baseline","baseline_metrics")):
        repeated_summary[model_name]={}
        for metric in metrics:
            values=np.array([result[metrics_key][metric] for result in results],dtype=float)
            repeated_summary[model_name][metric]={"mean":round(float(values.mean()),4),"std":round(float(values.std(ddof=1)),4)}
    return {**primary["model_metrics"],"balanced_metrics":primary["balanced_metrics"],"baseline_metrics":primary["baseline_metrics"],
            **{key:value for key,value in primary.items() if key not in {"model_metrics","baseline_metrics"}},
            "generator_seeds":list(seeds),"repeated_run_summary":repeated_summary}

if __name__=="__main__":
    import json; print(json.dumps(run(),indent=2))
