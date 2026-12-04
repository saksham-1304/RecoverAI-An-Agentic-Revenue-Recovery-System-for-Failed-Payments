import random
from datetime import datetime,timedelta,timezone
import pandas as pd

FAILURES={
 "BANK_TIMEOUT":("Bank timeout",.82),"NETWORK_ERROR":("Network error",.78),
 "AUTHENTICATION_FAILURE":("Authentication failure",.45),
 "INSUFFICIENT_FUNDS":("Insufficient funds",.28),
 "LIMIT_EXCEEDED":("Transaction limit exceeded",.20),
 "CUSTOMER_CANCELLED":("Customer cancelled",.12),"UNKNOWN":("Unknown failure",.38)}

def generate(n=1000,seed=42):
    rng=random.Random(seed); start=datetime.now(timezone.utc)-timedelta(days=45); rows=[]
    for i in range(n):
        amount=round(rng.choice([rng.uniform(299,4999),rng.uniform(5000,14999),rng.uniform(15000,50000)]),2)
        code=rng.choice(list(FAILURES)); reason,base=FAILURES[code]
        success=min(.99,max(.02,rng.gauss(.72 if code in ("BANK_TIMEOUT","NETWORK_ERROR") else .48,.16)))
        attempts=rng.randint(0,3); tenure=rng.randint(10,1200); retry=rng.randint(0,2)
        logit=-1.2+2*base+1.25*success+.00035*min(amount,10000)-.65*retry-.55*attempts+(0.35 if tenure>180 else 0)+rng.gauss(0,.65)
        p=1/(1+pow(2.718281828,-logit)); recovered=rng.random()<p
        rows.append({"transaction_id":f"txn_{i+1:05d}","customer_id":f"cust_{rng.randint(1,250):04d}",
          "amount":amount,"payment_method":rng.choice(["upi","card","netbanking","wallet"]),
          "failure_code":code,"failure_reason":reason,"previous_attempts":attempts,
          "previous_success_rate":round(success,4),"customer_tenure_days":tenure,
          "retry_count":retry,"status":"failed","recovered_amount":0,
          "created_at":(start+timedelta(minutes=i*37)).isoformat(),"label_recovered":int(recovered)})
    return pd.DataFrame(rows)
