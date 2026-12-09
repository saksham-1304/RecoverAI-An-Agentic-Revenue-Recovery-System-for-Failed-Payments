import json
from .db import init_db,connect
from .data_generator import generate
from .model import train,save
def main():
    init_db(); df=generate(1000); save(train(df.sample(frac=.8,random_state=7)))
    c=connect(); c.execute("DELETE FROM transactions"); c.execute("DELETE FROM audit")
    for _,r in df.iterrows():
        metadata={
            "label_recovered":int(r.label_recovered),
            "gateway":r.gateway,"transaction_hour":int(r.transaction_hour),"day_of_week":int(r.day_of_week),
            "merchant_category":r.merchant_category,"customer_historical_failure_rate":float(r.customer_historical_failure_rate),
            "gateway_failure_rate":float(r.gateway_failure_rate),"time_since_last_failed_attempt":int(r.time_since_last_failed_attempt),
        }
        c.execute("INSERT INTO transactions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (r.transaction_id,r.customer_id,float(r.amount),r.payment_method,r.failure_code,r.failure_reason,int(r.previous_attempts),
         float(r.previous_success_rate),int(r.customer_tenure_days),int(r.retry_count),"failed",0,r.created_at,json.dumps(metadata)))
    c.commit(); c.close(); print("Seeded 1,000 synthetic transactions and trained model.")
if __name__=="__main__": main()
