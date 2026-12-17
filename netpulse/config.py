"""Settings for NetPulse AI."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_env():
    """Read KEY=VALUE lines from .env (the API key is never printed or committed)."""
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "netpulse.db"
CHROMA_DIR = DATA_DIR / "chroma"
MODEL_PATH = DATA_DIR / "complaint_classifier.joblib"
KNOWLEDGE_DIR = ROOT / "knowledge"
MAX_AGENT_STEPS = 6
SQL_ROW_LIMIT = 200

# Hyderabad areas served by the (simulated) operator, with approximate centre coordinates
AREAS = {
    "Gachibowli": (17.4401, 78.3489), "HITEC City": (17.4474, 78.3762), "Madhapur": (17.4483, 78.3915),
    "Kondapur": (17.4600, 78.3640), "Kukatpally": (17.4849, 78.4138), "Miyapur": (17.4968, 78.3614),
    "Ameerpet": (17.4375, 78.4483), "Begumpet": (17.4447, 78.4664), "Secunderabad": (17.4399, 78.4983),
    "Banjara Hills": (17.4126, 78.4482), "Mehdipatnam": (17.3950, 78.4400), "Charminar": (17.3616, 78.4747),
    "Dilsukhnagar": (17.3688, 78.5247), "LB Nagar": (17.3457, 78.5522), "Uppal": (17.4058, 78.5591),
}
# Other ways people write the same area
AREA_ALIASES = {
    "gachibowli": "Gachibowli", "gachibowlli": "Gachibowli", "gachi": "Gachibowli",
    "hitec city": "HITEC City", "hitech city": "HITEC City", "hitec": "HITEC City", "hitech": "HITEC City", "cyber towers": "HITEC City",
    "madhapur": "Madhapur", "kondapur": "Kondapur", "kukatpally": "Kukatpally", "kphb": "Kukatpally",
    "miyapur": "Miyapur", "ameerpet": "Ameerpet", "ameerpeth": "Ameerpet", "begumpet": "Begumpet",
    "secunderabad": "Secunderabad", "secbad": "Secunderabad", "banjara hills": "Banjara Hills", "banjara": "Banjara Hills",
    "mehdipatnam": "Mehdipatnam", "charminar": "Charminar", "old city": "Charminar",
    "dilsukhnagar": "Dilsukhnagar", "dsnr": "Dilsukhnagar", "lb nagar": "LB Nagar", "l.b. nagar": "LB Nagar", "lbnagar": "LB Nagar",
    "uppal": "Uppal",
}
CATEGORIES = ["no_signal", "slow_internet", "call_drop", "billing_recharge", "spam_fraud", "other"]
