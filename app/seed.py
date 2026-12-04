import json
from .db import init_db,connect
from .data_generator import generate
from .model import train,save
def main():
    init_db(); df=generate(1000); save(train(df.sample(frac=.8,random_state=7)))
    c=connect(); c.execute("DELETE FROM transactions"); c.execute("DELETE FROM audit")
    for _,r in df.iterrows():
        c.execute("INSERT INTO transactions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (r.transaction_id,r.customer_id,float(r.amount),r.payment_method,r.failure_code,r.failure_reason,int(r.previous_attempts),
         float(r.previous_success_rate),int(r.customer_tenure_days),int(r.retry_count),"failed",0,r.created_at,json.dumps({"label_recovered":int(r.label_recovered)})))
    c.commit(); c.close(); print("Seeded 1,000 synthetic transactions and trained model.")
if __name__=="__main__": main()
