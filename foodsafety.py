"""Core Python cleaning and transparent inspection rules."""
from collections import Counter
from datetime import datetime
from difflib import get_close_matches
import re

FILES = ("establishments", "inspections", "violations", "violation_codes")
MAX_SCORE = 200
SEED = 42
INITIAL = "initial"

def load_table(filename, label, max_rows=None, required=()):
    import pandas as pd
    df = pd.read_csv(filename, dtype=str, keep_default_na=False, nrows=max_rows)
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{label}: missing columns {sorted(missing)}")
    records = df.to_dict("records")
    print(f"{label}: {len(records):,} rows")
    return records

def tidy_text(value):
    return " ".join(str(value or "").strip().split())

def canonical_map(values, expected, aliases=None):
    """Choose frequent normalized spellings, then map close variants."""
    counts = Counter(tidy_text(v).casefold() for v in values if tidy_text(v))
    names = [name for name, _ in counts.most_common(expected)]
    display = {n: Counter(tidy_text(v) for v in values if tidy_text(v).casefold()==n).most_common(1)[0][0]
               for n in names}
    mapping = dict(display)
    for value in counts:
        if value not in mapping:
            matches = get_close_matches(value, names, n=2, cutoff=.86)
            if len(matches)==1:
                mapping[value] = display[matches[0]]
    for alias, target in (aliases or {}).items():
        mapping[tidy_text(alias).casefold()] = target
    return mapping

def clean_borough(value, mapping):
    return mapping.get(tidy_text(value).casefold(), "Unknown")

def clean_cuisine(value, mapping):
    return mapping.get(tidy_text(value).casefold(), "Unknown")

def clean_zip(value):
    try:
        text = str(value).strip()
        if re.fullmatch(r"\d{1,5}", text):
            text = text.zfill(5)
        elif re.fullmatch(r"\d{5}-\d{4}", text):
            text = text[:5]
        else:
            return None
        return text if text != "00000" else None
    except (ValueError, TypeError):
        return None

def clean_date(value):
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%Y/%m/%d",
                "%Y-%m-%d %H:%M:%S", "%d-%b-%Y"):
        try:
            date = datetime.strptime(str(value).strip(), fmt).date()
            return None if date.isoformat()=="1900-01-01" else date
        except (ValueError, TypeError):
            pass
    return None

def clean_score(value):
    try:
        score = int(str(value).strip())
        return score if 0 <= score <= MAX_SCORE else None
    except (ValueError, TypeError):
        return None

def clean_grade(value):
    text = tidy_text(value).upper()
    return {"A":"A","B":"B","C":"C","Z":"Z","GRADE PENDING":"Z",
            "PENDING":"Z","P":"P","N":"N"}.get(text)

def clean_bool(value):
    return tidy_text(value).casefold() in ("1","true","y","yes")

def grade_from_score(score):
    if score is None or not 0 <= score <= MAX_SCORE:
        return None
    if score <= 13:
        return "A"
    elif score <= 27:
        return "B"
    return "C"

def risk_label(record):
    action = tidy_text(record.get("action")).casefold()
    kind = tidy_text(record.get("inspection_type")).casefold()
    score = record.get("score")
    critical = record.get("critical_count") or 0
    if "closed by doh" in action:
        return "Closed"
    elif "pre-permit" in kind or "pre permit" in kind:
        return "Pre-permit"
    elif score is None:
        return "Unscored"
    elif score >= 28 or critical >= 3:
        return "High risk"
    elif score >= 14 or critical >= 1:
        return "Elevated risk"
    elif score >= 10:
        return "Watch"
    return "Low risk"

def name_features(name):
    capitals = 0
    for char in name:
        if char.isupper():
            capitals += 1
    words = 0
    for word in name.split():
        words += 1
    return capitals, words

def count_values(values):
    result = {}
    for value in values:
        result[value] = result.get(value, 0) + 1
    return result

def clean_core(raw):
    log = Counter()
    es, ins, vs, codes = (raw[name] for name in FILES)
    bm = canonical_map([r.get("borough","") for r in es], 5)
    cm = canonical_map([r.get("cuisine","") for r in es], 36)
    def changed(field, old, new):
        if new is None or new == "Unknown":
            log[field+"_failed"] += 1
        elif str(old).strip() != str(new):
            log[field+"_repaired"] += 1
    establishments = {}
    for r in es:
        eid = tidy_text(r.get("est_id"))
        if not eid or eid in establishments:
            log["establishment_duplicate_or_blank"] += 1
            continue
        e = r.copy()
        e["est_id"] = eid
        for field, fn, mapping in (("borough",clean_borough,bm),("cuisine",clean_cuisine,cm)):
            e[field] = fn(r.get(field),mapping)
            changed(field,r.get(field),e[field])
        e["zip_code"] = clean_zip(r.get("zip_code"))
        e["permit_date"] = clean_date(r.get("permit_date"))
        changed("zip_code",r.get("zip_code"),e["zip_code"])
        changed("permit_date",r.get("permit_date"),e["permit_date"])
        try:
            e["group_outlets"] = max(1,int(r["group_outlets"]))
        except (ValueError,TypeError,KeyError):
            e["group_outlets"] = None
        establishments[eid] = e
    # Check observed ZIP prefixes against the most common borough in the register.
    prefixes = {}
    for e in establishments.values():
        if e["zip_code"] and e["borough"]!="Unknown":
            prefixes.setdefault(e["zip_code"][:3],Counter())[e["borough"]] += 1
    for e in establishments.values():
        z = e["zip_code"]
        e["zip_borough_mismatch"] = bool(z and z[:3] in prefixes and
            e["borough"]!="Unknown" and prefixes[z[:3]].most_common(1)[0][0]!=e["borough"])
        log["zip_borough_mismatch"] += e["zip_borough_mismatch"]
    lookup = {}
    for r in codes:
        key = tidy_text(r.get("violation_code")).upper()
        if key and key not in lookup:
            lookup[key] = dict(r, violation_code=key, points=clean_score(r.get("points")),
                               is_critical=clean_bool(r.get("is_critical")))
    visits, seen_ids, seen_keys = {}, set(), set()
    for r in ins:
        iid, eid = tidy_text(r.get("inspection_id")), tidy_text(r.get("est_id"))
        if not iid or iid in seen_ids:
            log["duplicate_id"] += 1
            continue
        seen_ids.add(iid)
        date = clean_date(r.get("inspection_date"))
        if date is None:
            log["placeholder_or_bad_date"] += 1
            continue
        if eid not in establishments:
            log["orphan_establishment"] += 1
            continue
        kind = tidy_text(r.get("inspection_type")).casefold()
        key = (eid,date,kind)
        if key in seen_keys:
            log["duplicate_visit"] += 1
            continue
        seen_keys.add(key)
        v = dict(r, inspection_id=iid, est_id=eid, inspection_date=date,
                 inspection_type=kind, score=clean_score(r.get("score")),
                 grade=clean_grade(r.get("grade")))
        changed("score",r.get("score"),v["score"])
        changed("grade",r.get("grade"),v["grade"])
        visits[iid] = v
    citations, seen_citations, totals, criticals, nviol, incomplete = [], set(), {}, {}, {}, set()
    for r in vs:
        vid, iid = tidy_text(r.get("violation_id")), tidy_text(r.get("inspection_id"))
        if not vid or vid in seen_citations:
            log["duplicate_violation_id"] += 1
            continue
        seen_citations.add(vid)
        if iid not in visits:
            log["orphan_violation"] += 1
            continue
        code = tidy_text(r.get("violation_code")).upper() or "__UNKNOWN__"
        if code not in lookup:
            log["unknown_code"] += 1
            lookup[code] = dict(violation_code=code,description="Unknown",category="Unknown",
                                is_critical=False,points=None)
        point = lookup[code]["points"]
        if point is None:
            incomplete.add(iid)
        else:
            totals[iid] = totals.get(iid,0)+point
        criticals[iid] = criticals.get(iid,0)+int(lookup[code]["is_critical"])
        nviol[iid] = nviol.get(iid,0)+1
        citations.append(dict(r,violation_id=vid,inspection_id=iid,violation_code=code))
    for iid,v in visits.items():
        computed = totals.get(iid) if iid in nviol and iid not in incomplete else None
        if v["score"] is None and computed is not None and computed <= MAX_SCORE:
            v["score"] = computed
            log["score_recomputed"] += 1
        elif v["score"] is not None and computed is not None and v["score"]!=computed:
            log["score_disagreement"] += 1
        v["violation_count"] = nviol.get(iid,0)
        v["critical_count"] = criticals.get(iid,0)
        v["grade_imputed"] = v["grade"] is None
        if v["grade"] is None:
            score = v["score"]
            if "pre-permit" in v["inspection_type"] or "pre permit" in v["inspection_type"]:
                v["grade"] = "N"
            elif "initial" in v["inspection_type"] and score is not None and score >=14:
                v["grade"] = "Z"
            else:
                v["grade"] = grade_from_score(score)
        v["risk_label"] = risk_label(v)
    return list(establishments.values()), list(visits.values()), citations, list(lookup.values()), log
