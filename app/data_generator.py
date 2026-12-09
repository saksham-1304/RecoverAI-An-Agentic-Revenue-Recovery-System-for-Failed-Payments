import random
import math
from datetime import datetime,timedelta,timezone
import pandas as pd

FAILURES={
 "BANK_TIMEOUT":("Bank timeout",.82),"NETWORK_ERROR":("Network error",.78),
 "AUTHENTICATION_FAILURE":("Authentication failure",.45),
 "INSUFFICIENT_FUNDS":("Insufficient funds",.28),
 "LIMIT_EXCEEDED":("Transaction limit exceeded",.20),
 "CUSTOMER_CANCELLED":("Customer cancelled",.12),"UNKNOWN":("Unknown failure",.38)}

def generate(n=1000,seed=42,*,label_noise=.65,network_failure_multiplier=1.0,
             amount_multiplier=1.0,retry_effect=1.0,customer_history_shift=0.0):
    if n < 1:
        raise ValueError("n must be a positive integer")
    for name,value in (("label_noise",label_noise),("network_failure_multiplier",network_failure_multiplier),
                       ("amount_multiplier",amount_multiplier),("retry_effect",retry_effect),
                       ("customer_history_shift",customer_history_shift)):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if label_noise < 0 or network_failure_multiplier <= 0 or amount_multiplier <= 0 or retry_effect < 0:
        raise ValueError("Noise/effect multipliers and amount scale must be non-negative; frequency and amount scales must be positive")
    rng=random.Random(seed); start=datetime(2026,1,1,tzinfo=timezone.utc); rows=[]
    gateways=("razorpay","hdfc_gateway","axis_gateway","stripe_sandbox")
    merchants=("retail","travel","subscription","education","grocery")
    customers={}
    for i in range(1,251):
        customers[f"cust_{i:04d}"]={
            "historical_failure_rate":round(max(.05,min(.75,rng.gauss(.30,.12)+customer_history_shift)),4),
            "preferred_gateway":rng.choice(gateways),
            "merchant_category":rng.choice(merchants),
        }
    gateway_failure={gateway:round(rng.uniform(.08,.28),4) for gateway in gateways}
    for i in range(n):
        customer_id=f"cust_{rng.randint(1,250):04d}"
        customer=customers[customer_id]
        gateway=rng.choice([customer["preferred_gateway"],rng.choice(gateways),rng.choice(gateways)])
        gateway_penalty=gateway_failure[gateway]
        codes=list(FAILURES)
        gateway_condition_multiplier=1+2*gateway_penalty
        weights=[
            network_failure_multiplier*gateway_condition_multiplier
            if code in ("BANK_TIMEOUT","NETWORK_ERROR") else 1.0
            for code in codes
        ]
        code=rng.choices(codes,weights=weights,k=1)[0]; reason,base=FAILURES[code]
        amount=round(rng.choice([rng.uniform(299,4999),rng.uniform(5000,14999),rng.uniform(15000,50000)])*amount_multiplier,2)
        created_at=start+timedelta(minutes=i*37)
        hour=created_at.hour; weekday=created_at.weekday()
        success=min(.99,max(.02,rng.gauss(.72 if code in ("BANK_TIMEOUT","NETWORK_ERROR") else .48,.16)))
        attempts=rng.randint(0,3); tenure=rng.randint(10,1200); retry=rng.randint(0,2)
        time_since_last=rng.choice([rng.randint(1,20),rng.randint(21,240),rng.randint(241,1440)])
        hour_effect=.18 if 9 <= hour <= 21 else -.12
        logit=(-1.20+2*base+1.25*success+.00035*min(amount,10000)-.65*retry-.55*attempts
               +(0.35 if tenure>180 else 0)-.55*customer["historical_failure_rate"]
               -.8*gateway_penalty+hour_effect+(.10 if weekday<5 else -.08)
               -.65*retry*(retry_effect-1)
               +(0.12 if time_since_last<=60 else -.05)+rng.gauss(0,label_noise))
        p=1/(1+pow(2.718281828,-logit)); recovered=rng.random()<p
        rows.append({"transaction_id":f"txn_{i+1:05d}","customer_id":customer_id,
          "amount":amount,"payment_method":rng.choice(["upi","card","netbanking","wallet"]),
          "failure_code":code,"failure_reason":reason,"previous_attempts":attempts,
          "previous_success_rate":round(success,4),"customer_tenure_days":tenure,
          "retry_count":retry,"gateway":gateway,"transaction_hour":hour,"day_of_week":weekday,
          "merchant_category":customer["merchant_category"],
          "customer_historical_failure_rate":customer["historical_failure_rate"],
          "gateway_failure_rate":gateway_penalty,"time_since_last_failed_attempt":time_since_last,
          "status":"failed","recovered_amount":0,
          "created_at":created_at.isoformat(),"label_recovered":int(recovered)})
    return pd.DataFrame(rows)
