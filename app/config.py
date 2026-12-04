import os
from dotenv import load_dotenv
load_dotenv()

OPENAI_API_KEY=os.getenv("OPENAI_API_KEY","")
OPENAI_MODEL=os.getenv("OPENAI_MODEL","gpt-4.1-mini")
MAX_AUTONOMOUS_AMOUNT=float(os.getenv("MAX_AUTONOMOUS_AMOUNT","10000"))
MAX_RETRIES=int(os.getenv("MAX_RETRIES","2"))
MIN_RECOVERY_CONFIDENCE=float(os.getenv("MIN_RECOVERY_CONFIDENCE","0.70"))
