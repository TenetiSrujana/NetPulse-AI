"""
Unique NetPulse insights (things complaint dashboards usually don't show):

  compensation(incident)  - TRAI outage compensation: who is eligible, rebate days under the 2024 rule vs
                            the amendment effective 1 Jan 2027, and the estimated cost to the operator
  early_warning(incident) - how many minutes BEFORE customers flooded support the network data already showed
                            the problem (alarm or KPI anomaly), i.e. how early an operator could have acted
  silent_customers(inc)   - most affected customers never complain; how many would a proactive message reach
  timeline(incident)      - complaints per 30 minutes next to tower availability and latency, for the chart
  sno_report(incident)    - a draft Significant Network Outage record for the regulator (outage > 4 hours)

Compensation figures are ESTIMATES that show the method; the final amounts follow the notified TRAI text.
"""
import math
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np

from netpulse import agent

FMT = "%Y-%m-%d %H:%M"
SNO_HOURS = 4          # TRAI: significant network outage = service unavailable for more than 4 hours
COMP_HOURS = 24        # compensation applies when the outage lasts more than 24 hours
FULL_DAY_2027 = 12     # 2027 amendment: > 12 hours of outage in a calendar day counts as one full day
SURGE = 20             # complaints at which support is "flooded" (customer policy: 20 complaints in 2 hours)


def _inc(incident_id):
    r = agent._rows("SELECT * FROM incidents WHERE incident_id = ?", (incident_id,))
    return r[0] if r else None


def _per_day_hours(start, end):
    """Split an outage into hours per calendar day."""
    out, t = [], start
    while t < end:
        day_end = datetime(t.year, t.month, t.day) + timedelta(days=1)
        seg_end = min(end, day_end)
        out.append({"date": t.strftime("%Y-%m-%d"), "hours": round((seg_end - t).total_seconds() / 3600, 2)})
        t = seg_end
    return out


def compensation(incident_id):
    inc = _inc(incident_id)
    if not inc or not inc["alarm_start"] or inc["alarm_type"] not in ("fiber_cut", "power_failure"):
        return {"applies": False, "reason": "No service outage (congestion or unknown cause): service stayed available."}
    start, end = datetime.strptime(inc["alarm_start"], FMT), datetime.strptime(inc["alarm_end"], FMT)
    hours = (end - start).total_seconds() / 3600
    days = _per_day_hours(start, end)
    for d in days:
        d["counts_as_full_day_2027"] = d["hours"] > FULL_DAY_2027
    days_2024 = round(hours / 24, 2)                                   # proportional: actual outage time in days
    days_2027 = sum(1 for d in days if d["counts_as_full_day_2027"]) + sum(
        d["hours"] / 24 for d in days if not d["counts_as_full_day_2027"])
    days_2027 = round(days_2027, 2)
    applies = hours > COMP_HOURS
    cust = agent._rows("SELECT plan_type, plan_price, COUNT(*) AS n FROM customers WHERE home_area = ? GROUP BY plan_type, plan_price",
                       (inc["area"],))
    post = [c for c in cust if c["plan_type"] == "postpaid"]
    pre = [c for c in cust if c["plan_type"] == "prepaid"]

    def rebate(d):
        return round(sum(c["plan_price"] / 30 * d * c["n"] for c in post))
    return {
        "applies": applies, "area": inc["area"], "outage_hours": round(hours, 1),
        "rule": "More than 24 hours: postpaid get a proportional rent rebate, prepaid get validity extended by the outage days, within one week of the fix.",
        "per_day": days,
        "days_2024_rule": days_2024, "days_2027_rule": days_2027,
        "postpaid_customers": sum(c["n"] for c in post), "prepaid_customers": sum(c["n"] for c in pre),
        "postpaid_rebate_rs_2024": rebate(days_2024) if applies else 0,
        "postpaid_rebate_rs_2027": rebate(days_2027) if applies else 0,
        "prepaid_validity_days_2024": math.ceil(days_2024) if applies else 0,
        "prepaid_validity_days_2027": math.ceil(days_2027) if applies else 0,
        "note": "Estimate for this simulated operator. Under the 2027 amendment a calendar day with more than 12 hours of outage counts as a full day.",
    }


def timeline(incident_id, bucket_minutes=30):
    inc = _inc(incident_id)
    if not inc:
        return {}
    s = datetime.strptime(inc["first_complaint"], FMT) - timedelta(hours=3)
    e = datetime.strptime(inc["last_complaint"], FMT) + timedelta(hours=2)
    if inc["alarm_start"] and inc["alarm_type"] != "high_latency":
        s = min(s, datetime.strptime(inc["alarm_start"], FMT) - timedelta(hours=1))
    if (e - s) > timedelta(days=3):  # recurring incidents: show the last 2 days
        s = e - timedelta(days=2)
    rows = agent._rows("""SELECT c.created_at FROM complaint_insights i JOIN complaints c USING (complaint_id)
                          WHERE i.incident_id = ? AND c.created_at BETWEEN ? AND ?""", (incident_id, s.strftime(FMT), e.strftime(FMT)))
    counts = defaultdict(int)
    for r in rows:
        t = datetime.strptime(r["created_at"], FMT)
        counts[(t - s) // timedelta(minutes=bucket_minutes)] += 1
    n = int((e - s) / timedelta(minutes=bucket_minutes)) + 1
    labels = [(s + i * timedelta(minutes=bucket_minutes)).strftime("%d %b %H:%M") for i in range(n)]
    towers = [t for t in (inc["towers"] or "").split(",") if t]
    kpi = agent._rows(f"""SELECT hour, AVG(availability_pct) AS avail, AVG(latency_ms) AS lat FROM cell_kpis
                          WHERE tower_id IN ({",".join("?" * len(towers)) or "''"}) AND hour BETWEEN ? AND ?
                          GROUP BY hour ORDER BY hour""", (*towers, s.strftime("%Y-%m-%d %H:00"), e.strftime("%Y-%m-%d %H:00")))
    by_hour = {k["hour"]: k for k in kpi}
    avail, lat = [], []
    for i in range(n):
        h = (s + i * timedelta(minutes=bucket_minutes)).strftime("%Y-%m-%d %H:00")
        avail.append(round(by_hour[h]["avail"], 1) if h in by_hour else None)
        lat.append(round(by_hour[h]["lat"], 1) if h in by_hour else None)
    return {"labels": labels, "complaints": [counts.get(i, 0) for i in range(n)], "availability": avail, "latency": lat}


def early_warning(incident_id):
    """Minutes between the first network signal (alarm or KPI anomaly) and the moment support was flooded."""
    inc = _inc(incident_id)
    if not inc:
        return {}
    comp = agent._rows("""SELECT c.created_at FROM complaint_insights i JOIN complaints c USING (complaint_id)
                          WHERE i.incident_id = ? ORDER BY c.created_at""", (incident_id,))
    times = [datetime.strptime(r["created_at"], FMT) for r in comp]
    if not times:
        return {}
    first_complaint = times[0]
    flood = next((times[i] for i in range(SURGE - 1, len(times)) if times[i] - times[i - SURGE + 1] <= timedelta(hours=2)), None)
    # Network signal: the alarm, or the first KPI hour where a tower's latency/availability is far from its normal (z-score)
    signal, how = None, ""
    if inc["alarm_start"]:
        signal, how = datetime.strptime(inc["alarm_start"], FMT), f"network alarm '{inc['alarm_type']}'"
    if (inc["likely_cause"] or "").startswith("Recurring"):
        return {"network_signal_at": None, "signal_source": "tower latency above the 75 ms benchmark every evening",
                "first_complaint_at": first_complaint.strftime(FMT), "support_flooded_at": None, "minutes_earlier": None,
                "meaning": "This repeats every evening, so it is a capacity problem: plan capacity instead of reacting daily."}
    towers = [t for t in (inc["towers"] or "").split(",") if t]
    if towers and signal is None:  # no alarm: fall back to KPI anomalies (z-score against the tower's normal)
        k = agent._rows(f"""SELECT tower_id, hour, availability_pct, latency_ms FROM cell_kpis
                            WHERE tower_id IN ({",".join("?" * len(towers))}) ORDER BY hour""", tuple(towers))
        lat = np.array([r["latency_ms"] for r in k]); av = np.array([r["availability_pct"] for r in k])
        mu, sd = np.median(lat), (np.percentile(lat, 75) - np.percentile(lat, 25)) / 1.35 or 1
        win_start = first_complaint - timedelta(hours=6)
        for r, l, a in zip(k, lat, av):
            t = datetime.strptime(r["hour"], "%Y-%m-%d %H:00")
            if win_start <= t <= first_complaint and (a < 90 or (l - mu) / sd > 4):
                if signal is None or t < signal:
                    signal, how = t, f"KPI anomaly on {r['tower_id']} ({'availability ' + str(a) + '%' if a < 90 else 'latency ' + str(l) + ' ms'})"
                break
    lead = round((flood - signal).total_seconds() / 60) if (flood and signal) else None
    return {"network_signal_at": signal.strftime(FMT) if signal else None, "signal_source": how,
            "first_complaint_at": first_complaint.strftime(FMT), "support_flooded_at": flood.strftime(FMT) if flood else None,
            "minutes_earlier": lead,
            "meaning": (f"The network showed the problem {lead} minutes before {SURGE} complaints arrived. "
                        "NetPulse can alert the team and message customers in that window.") if lead and lead > 0 else ""}


def silent_customers(incident_id):
    inc = _inc(incident_id)
    if not inc:
        return {}
    total = agent._rows("SELECT COUNT(*) AS n FROM customers WHERE home_area = ?", (inc["area"],))[0]["n"]
    complained = agent._rows("""SELECT COUNT(DISTINCT c.customer_id) AS n FROM complaint_insights i JOIN complaints c USING (complaint_id)
                                WHERE i.incident_id = ?""", (incident_id,))[0]["n"]
    return {"customers_in_area": total, "complained": complained, "silent": max(0, total - complained),
            "silent_pct": round(100 * max(0, total - complained) / total, 1) if total else None,
            "meaning": "Most affected customers never complain. A proactive message reaches all of them, not only the ones who wrote in."}


def sno_report(incident_id):
    inc = _inc(incident_id)
    if not inc or not inc["outage_hours"] or inc["outage_hours"] <= SNO_HOURS:
        return None
    c = compensation(incident_id)
    return {"report_type": "Significant Network Outage (wireless) - draft for regulatory reporting",
            "area": f"{inc['area']}, Hyderabad", "cause": inc["likely_cause"], "towers_affected": inc["towers"],
            "outage_start": inc["alarm_start"], "outage_end": inc["alarm_end"], "duration_hours": inc["outage_hours"],
            "customers_in_area": c.get("postpaid_customers", 0) + c.get("prepaid_customers", 0),
            "compensation_applicable": bool(c.get("applies")),
            "status": "draft - must be reviewed and submitted by the regulatory team"}
