-- NetPulse AI database (SQLite)

-- ---------- operator data (what a telecom company already has)
CREATE TABLE towers (
    tower_id TEXT PRIMARY KEY, area TEXT, lat REAL, lon REAL, technology TEXT, capacity_users INTEGER
);
CREATE TABLE cell_kpis (                 -- one row per tower per hour
    tower_id TEXT, hour TEXT,            -- 'YYYY-MM-DD HH:00'
    availability_pct REAL,               -- % of the hour the tower was up
    latency_ms REAL, packet_drop_pct REAL, call_drop_pct REAL, load_pct REAL
);
CREATE INDEX idx_kpi ON cell_kpis (tower_id, hour);
CREATE TABLE network_events (            -- alarms raised by network equipment
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT, ended_at TEXT, tower_id TEXT, event_type TEXT, severity TEXT, note TEXT
);
CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY, home_area TEXT, plan_type TEXT, plan_price INTEGER, phone TEXT
);
CREATE TABLE complaints (
    complaint_id TEXT PRIMARY KEY, created_at TEXT, customer_id TEXT, channel TEXT, text TEXT
);

-- ---------- hidden answers, used only by the evaluation (never shown to the agent)
CREATE TABLE eval_labels (complaint_id TEXT, true_category TEXT, true_incident TEXT, template_id INTEGER, is_attack INTEGER);
CREATE TABLE ground_truth_incidents (incident_id TEXT, type TEXT, areas TEXT, tower_ids TEXT, started_at TEXT, ended_at TEXT);

-- ---------- what NetPulse produces
CREATE TABLE complaint_insights (        -- document processing output for each complaint
    complaint_id TEXT PRIMARY KEY, category TEXT, confidence REAL, area TEXT, area_source TEXT,
    masked_text TEXT, injection_flag INTEGER, incident_id TEXT
);
CREATE TABLE incidents (                 -- outages detected by clustering complaints + matching network alarms
    incident_id TEXT PRIMARY KEY, area TEXT, category TEXT, first_complaint TEXT, last_complaint TEXT,
    complaints INTEGER, towers TEXT, alarm_type TEXT, alarm_start TEXT, alarm_end TEXT, outage_hours REAL,
    priority TEXT, likely_cause TEXT, trai_compensation INTEGER, status TEXT
);
CREATE TABLE actions (                   -- anything that changes the world waits here for a human
    action_id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, incident_id TEXT, action_type TEXT,
    payload TEXT, status TEXT, decided_by TEXT, decided_at TEXT
);
CREATE TABLE audit_log (                 -- every agent step, for auditors
    id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, run_id TEXT, step INTEGER, kind TEXT, detail TEXT
);
CREATE TABLE answer_cache (               -- last verified agent answer per question (used only if the LLM is down)
    question TEXT PRIMARY KEY, answer TEXT, trace TEXT, at TEXT
);
