"""
FastAPI service for NetPulse AI.
Run:  uvicorn netpulse.api:app --port 8000   then open http://localhost:8000
"""
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from netpulse import agent, config

app = FastAPI(title="NetPulse AI", description="AI operations agent for telecom network complaints")
WEB = config.ROOT / "web"


class Ask(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)


class Decision(BaseModel):
    approve: bool
    by: str = Field("supervisor", max_length=40)


@app.get("/api/summary")
def summary():
    r = agent._rows
    return {
        "complaints": r("SELECT COUNT(*) AS n FROM complaints")[0]["n"],
        "towers": r("SELECT COUNT(*) AS n FROM towers")[0]["n"],
        "by_category": r("SELECT category, COUNT(*) AS n FROM complaint_insights GROUP BY category ORDER BY n DESC"),
        "prompt_injections_blocked": r("SELECT COUNT(*) AS n FROM complaint_insights WHERE injection_flag = 1")[0]["n"],
        "in_incidents": r("SELECT COUNT(*) AS n FROM complaint_insights WHERE incident_id IS NOT NULL")[0]["n"],
        "pending_actions": r("SELECT COUNT(*) AS n FROM actions WHERE status = 'awaiting_approval'")[0]["n"],
        "hourly": r("""SELECT substr(c.created_at,1,13) AS hour, COUNT(*) AS n,
                              SUM(CASE WHEN i.category IN ('no_signal','slow_internet','call_drop') THEN 1 ELSE 0 END) AS network
                       FROM complaints c JOIN complaint_insights i USING (complaint_id) GROUP BY hour ORDER BY hour"""),
        "towers_map": r("SELECT tower_id, area, lat, lon, technology FROM towers"),
    }


@app.get("/api/incidents")
def incidents():
    return agent._rows("SELECT * FROM incidents ORDER BY priority, complaints DESC")


@app.get("/api/incidents/{incident_id}")
def incident(incident_id: str):
    r = agent.get_incident(incident_id)
    if "error" in r:
        raise HTTPException(404, r["error"])
    return r


@app.post("/api/incidents/{incident_id}/investigate")
def investigate(incident_id: str):
    r = agent.investigate(incident_id)
    if "error" in r:
        raise HTTPException(404, r["error"])
    return r


@app.get("/api/complaints")
def complaints(incident_id: str | None = None, limit: int = 40):
    limit = max(1, min(limit, 200))
    if incident_id:
        return agent._rows("""SELECT i.complaint_id, c.created_at, c.channel, i.masked_text, i.category, i.confidence, i.area,
                                     i.injection_flag FROM complaint_insights i JOIN complaints c USING (complaint_id)
                              WHERE i.incident_id = ? ORDER BY c.created_at LIMIT ?""", (incident_id, limit))
    return agent._rows("""SELECT i.complaint_id, c.created_at, c.channel, i.masked_text, i.category, i.confidence, i.area,
                                 i.injection_flag, i.incident_id FROM complaint_insights i JOIN complaints c USING (complaint_id)
                          ORDER BY i.injection_flag DESC, c.created_at DESC LIMIT ?""", (limit,))


@app.post("/api/ask")
def ask(body: Ask):
    if not config.GEMINI_API_KEY:
        raise HTTPException(503, "Set GEMINI_API_KEY in .env to use the agent")
    return agent.ask(body.question)


@app.get("/api/actions")
def actions():
    rows = agent._rows("SELECT * FROM actions ORDER BY action_id DESC LIMIT 50")
    for r in rows:
        r["payload"] = json.loads(r["payload"])
    return rows


@app.post("/api/actions/{action_id}")
def decide(action_id: int, body: Decision):
    return agent.decide(action_id, body.approve, body.by)


@app.get("/api/audit")
def audit(limit: int = 60):
    return agent._rows("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (max(1, min(limit, 300)),))


@app.get("/api/evaluation")
def evaluation():
    f = config.DATA_DIR / "evaluation.json"
    return json.loads(f.read_text()) if f.exists() else {"note": "Run: python -m eval.run_eval"}


@app.get("/")
def home():
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=str(WEB)), name="static")
