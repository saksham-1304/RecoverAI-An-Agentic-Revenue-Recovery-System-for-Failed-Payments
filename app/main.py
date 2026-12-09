import json
from contextlib import asynccontextmanager
from datetime import datetime,timezone
from pathlib import Path
from fastapi import FastAPI,HTTPException,Query
from fastapi.responses import FileResponse,JSONResponse
from fastapi.staticfiles import StaticFiles
from .db import init_db,connect
from .model import load,predict,explain_prediction
from .planner import plan
from .policy import authorize
from .tools import execute
from .evaluate import run as eval_run

def now(): return datetime.now(timezone.utc).isoformat()

@asynccontextmanager
async def lifespan(app):
    init_db()
    if load() is None:
        from .seed import main; main()
    yield

app=FastAPI(title="RecoverAI",version="1.0.0",lifespan=lifespan)
STATIC=Path(__file__).parent/"static"; app.mount("/static",StaticFiles(directory=STATIC),name="static")
def tod(r):
    d=dict(r)
    try:d["metadata"]=json.loads(d.pop("metadata_json"))
    except:d["metadata"]={}
    d["simulated_action_value"]=d.pop("recovered_amount",0)
    return d
def audit(txid,event,actor,payload):
    c=connect(); c.execute("INSERT INTO audit(transaction_id,event_type,actor,payload_json,created_at) VALUES(?,?,?,?,?)",(txid,event,actor,json.dumps(payload),now())); c.commit(); c.close()

@app.get("/")
def root():return FileResponse(STATIC/"index.html")
@app.get("/api/health")
def health():
    c=connect(); n=c.execute("SELECT COUNT(*) c FROM transactions").fetchone()["c"]; c.close(); return {"status":"ok","transactions":n,"mode":"demo"}
@app.get("/api/transactions")
def transactions():
    c=connect(); r=c.execute("SELECT * FROM transactions ORDER BY created_at DESC LIMIT 100").fetchall(); c.close(); return [tod(x) for x in r]
@app.get("/api/transactions/{txid}")
def transaction(txid):
    c=connect(); r=c.execute("SELECT * FROM transactions WHERE id=?",(txid,)).fetchone(); c.close()
    if not r:raise HTTPException(404,"Transaction not found")
    return tod(r)

@app.post("/api/recover/{txid}")
def recover(txid):
    c=connect(); r=c.execute("SELECT * FROM transactions WHERE id=?",(txid,)).fetchone(); c.close()
    if not r:raise HTTPException(404,"Transaction not found")
    tx=tod(r)
    if tx["status"]!="failed":
        audit(txid,"action_blocked","policy_engine",{"reason":"Transaction has already been actioned","status":tx["status"]})
        raise HTTPException(409,"Transaction has already been actioned")
    model=load()
    if model is None:raise HTTPException(500,"Recovery model unavailable")
    p=predict(model,tx); audit(txid,"diagnosis","recovery_engine",{"probability":p,"failure_code":tx["failure_code"]})
    pl=plan(tx,p); audit(txid,"plan",pl.get("planner","agent"),pl); pol=authorize(tx,pl,p); audit(txid,"policy","policy_engine",pol)
    explanation=explain_prediction(model,tx)
    if not pol["allowed"]:return {"transaction":tx,"probability":p,"explanation":explanation,"plan":pl,"policy":pol,"execution":None}
    c=connect()
    claim=c.execute("UPDATE transactions SET status='recovery_pending' WHERE id=? AND status='failed'",(txid,))
    c.commit(); claimed=claim.rowcount==1; c.close()
    if not claimed:
        audit(txid,"action_blocked","policy_engine",{"reason":"Another request already claimed or actioned this transaction"})
        raise HTTPException(409,"Transaction is already being actioned or has been actioned")
    audit(txid,"action_claimed","policy_engine",{"action":pl["action"]})
    try:
        result=execute(tx,pl["action"])
    except Exception as exc:
        c=connect(); c.execute("UPDATE transactions SET status='failed' WHERE id=? AND status='recovery_pending'",(txid,)); c.commit(); c.close()
        audit(txid,"execution_failure","tool_layer",{"error":type(exc).__name__})
        raise HTTPException(502,"Simulator execution failed") from exc
    audit(txid,"execution" if result.ok else "execution_failure","tool_layer",result.as_dict())
    c=connect()
    status="recovery_actioned" if result.ok else "failed"
    retry_increment=int(result.ok and pl["action"]=="retry")
    action_value=float(tx["amount"]) if result.ok else 0
    c.execute("UPDATE transactions SET retry_count=retry_count+?,status=?,recovered_amount=? WHERE id=? AND status='recovery_pending'",
              (retry_increment,status,action_value,txid))
    c.commit(); c.close()
    return {"transaction":tx,"probability":p,"explanation":explanation,"plan":pl,"policy":pol,"execution":result.as_dict()}

@app.post("/api/simulate-failure/{txid}")
def simulate_failure(txid):
    c=connect(); r=c.execute("SELECT * FROM transactions WHERE id=?",(txid,)).fetchone(); c.close()
    if not r:raise HTTPException(404,"Transaction not found")
    tx=tod(r); p=predict(load(),tx); audit(txid,"diagnosis","recovery_engine",{"probability":p,"failure_code":tx["failure_code"]})
    pl=plan(tx,p); audit(txid,"plan",pl.get("planner","agent"),pl); pol=authorize(tx,pl,p); audit(txid,"policy","policy_engine",pol)
    if not pol["allowed"]: audit(txid,"failure_test","demo",{"blocked":True,"policy":pol}); return {"probability":p,"plan":pl,"policy":pol,"execution":None}
    result=execute(tx,pl["action"],True); audit(txid,"tool_failure","tool_layer",result.as_dict())
    return {"probability":p,"plan":pl,"policy":pol,"execution":result.as_dict()}

@app.get("/api/audit")
def audit_log():
    c=connect(); rows=c.execute("SELECT * FROM audit ORDER BY id DESC LIMIT 150").fetchall(); c.close(); out=[]
    for r in rows:
        d=dict(r); d["payload"]=json.loads(d.pop("payload_json")); out.append(d)
    return out
@app.get("/api/metrics")
def metrics():
    c=connect(); total=c.execute("SELECT COUNT(*) c FROM transactions").fetchone()["c"]; failed=c.execute("SELECT COUNT(*) c FROM transactions WHERE status='failed'").fetchone()["c"]
    actioned=c.execute("SELECT COUNT(*) c FROM transactions WHERE status='recovery_actioned'").fetchone()["c"]; action_value=c.execute("SELECT COALESCE(SUM(recovered_amount),0) s FROM transactions").fetchone()["s"]
    blocks=c.execute("SELECT COUNT(*) c FROM audit WHERE event_type='policy' AND payload_json LIKE '%blocked%'").fetchone()["c"]; c.close()
    return {"total":total,"failed":failed,"simulated_actions":actioned,"simulated_action_value":round(action_value,2),"policy_blocks":blocks}
@app.post("/api/evaluate")
def evaluate(rows:int=Query(default=10000,ge=100,le=20000)):return eval_run(n=rows)
@app.post("/api/reset")
def reset():
    from .seed import main; main(); return {"ok":True}
@app.exception_handler(Exception)
async def errors(request,exc):return JSONResponse(status_code=500,content={"error":"Internal error","detail":type(exc).__name__})
