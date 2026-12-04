import math
from .config import MAX_AUTONOMOUS_AMOUNT,MAX_RETRIES,MIN_RECOVERY_CONFIDENCE
ALLOWED={"retry","payment_link","escalate"}
TRANSIENT_FAILURES={"BANK_TIMEOUT","NETWORK_ERROR"}

def authorize(tx,plan,recovery_probability):
    plan_valid=isinstance(plan,dict)
    if not plan_valid: plan={}
    action=plan.get("action"); amount=float(tx["amount"]); retries=int(tx["retry_count"])
    try: conf=float(recovery_probability)
    except (TypeError,ValueError): conf=float("nan")
    confidence_valid=math.isfinite(conf) and 0<=conf<=1
    checks=[]; ok=True
    def add(name,passed,detail):
        nonlocal ok; checks.append({"name":name,"passed":bool(passed),"detail":detail}); ok=ok and bool(passed)
    add("valid_plan",plan_valid,"Planner output must be an object")
    add("supported_action",isinstance(action,str) and action in ALLOWED,action)
    if action=="retry":
        add("retry_budget",retries<MAX_RETRIES,f"{retries}/{MAX_RETRIES} retries used")
        add("transient_failure",tx.get("failure_code") in TRANSIENT_FAILURES,"Retry requires a bank timeout or network error")
    if action in ("retry","payment_link"):
        add("valid_amount",math.isfinite(amount) and amount>0,"Amount must be finite and greater than zero")
        add("amount_limit",amount<=MAX_AUTONOMOUS_AMOUNT,f"₹{amount:,.2f} <= ₹{MAX_AUTONOMOUS_AMOUNT:,.2f}")
        add("confidence_valid",confidence_valid,"Model probability must be finite and between 0 and 1")
        add("confidence_threshold",confidence_valid and conf>=MIN_RECOVERY_CONFIDENCE,f"{conf:.2f} >= {MIN_RECOVERY_CONFIDENCE:.2f}")
    if action=="escalate" or plan.get("requires_approval"):
        add("human_approval",False,"Human approval is required but no review workflow is available")
    return {"allowed":bool(ok),"checks":checks,"decision":"approved" if ok else "blocked",
            "reason":"All required policy checks passed." if ok else "One or more policy checks failed; autonomous execution blocked."}
