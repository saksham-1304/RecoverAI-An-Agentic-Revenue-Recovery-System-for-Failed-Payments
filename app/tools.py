import uuid

class ToolResult:
    def __init__(self,ok,action,message,reference=None,amount=0): self.ok=ok; self.action=action; self.message=message; self.reference=reference; self.amount=amount
    def as_dict(self): return self.__dict__

def execute(tx,action,simulate_failure=False):
    if simulate_failure:
        return ToolResult(False,action,"Simulated tool timeout. No external payment action was completed.")
    return ToolResult(True,action,"Demo simulator completed safely; no external payment was attempted.",f"sim_{uuid.uuid4().hex[:10]}",float(tx["amount"]))
