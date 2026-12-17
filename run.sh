#!/bin/bash
# One command: set up, build the data, run the pipeline, test, and open the dashboard.
#   ./run.sh            (needs GEMINI_API_KEY in .env for RAG, text-to-SQL and the agent)
#   ./run.sh --eval     (also run the full evaluation, about 2 minutes)
set -e
cd "$(dirname "$0")"
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; }
PY=.venv/bin/python
$PY -m netpulse.generate_data          # 1. a week of simulated Hyderabad network + complaint data
$PY -m netpulse.pipeline               # 2. classify complaints, detect incidents, find root causes
$PY -m netpulse.rag                    # 3. embed runbooks + TRAI rules into ChromaDB
$PY -m pytest -q                       # 4. tests
if [ "$1" = "--eval" ]; then $PY -m eval.run_eval; fi
echo "Dashboard: http://localhost:8000"
(sleep 2 && open http://localhost:8000 2>/dev/null || true) &
.venv/bin/uvicorn netpulse.api:app --host 127.0.0.1 --port 8000
