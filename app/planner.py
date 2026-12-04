import json,requests
from .config import OPENAI_API_KEY,OPENAI_MODEL

def deterministic_plan(tx,p):
    code=tx["failure_code"]; amount=float(tx["amount"]); retries=int(tx["retry_count"]); sr=float(tx["previous_success_rate"])
    transient=code in {"BANK_TIMEOUT","NETWORK_ERROR"}
    if retries>=2: action="escalate"; reason="Retry budget is exhausted; another autonomous retry is not permitted."
    elif amount>10000: action="payment_link"; reason="Amount exceeds autonomous retry threshold; use a bounded customer recovery path."
    elif transient and p>=.70 and sr>=.60: action="retry"; reason="Failure looks transient and customer payment history is strong."
    elif p>=.70: action="payment_link"; reason="Recovery probability is high enough for a customer-assisted payment-link workflow."
    else: action="escalate"; reason="Recovery confidence is insufficient for autonomous execution."
    return {"action":action,"confidence":round(p,4),"reason":reason,"requires_approval":action=="escalate" or amount>10000,"planner":"deterministic_fallback"}

def llm_plan(tx,p):
    if not OPENAI_API_KEY:return None
    system='''You are a payment revenue recovery planner. Return ONLY JSON.
Allowed actions: retry, payment_link, escalate.
Never invent API capabilities. Never approve money movement.
Fields: action, confidence, reason, requires_approval.
Financial authority is enforced by a separate deterministic policy engine.'''
    payload={"model":OPENAI_MODEL,"input":[{"role":"system","content":system},{"role":"user","content":json.dumps({"transaction":tx,"model_probability":p})}],"temperature":0}
    try:
        r=requests.post("https://api.openai.com/v1/responses",headers={"Authorization":f"Bearer {OPENAI_API_KEY}","Content-Type":"application/json"},json=payload,timeout=12)
        r.raise_for_status(); d=r.json(); s=d.get("output_text","").strip()
        if not s:
            for item in d.get("output",[]):
                for c in item.get("content",[]):
                    if c.get("type")=="output_text": s+=c.get("text","")
        o=json.loads(s); o["planner"]="llm"; o["confidence"]=float(o.get("confidence",p)); o["requires_approval"]=bool(o.get("requires_approval",False)); return o
    except Exception:return None

def plan(tx,p): return llm_plan(tx,p) or deterministic_plan(tx,p)
