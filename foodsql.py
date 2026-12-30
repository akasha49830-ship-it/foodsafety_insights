"""SQLite loader, query runner and independent Pandas checks."""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

FIELDS={
 "violation_codes":["violation_code","description","category","is_critical","points"],
 "establishments":["est_id","name","address","borough","zip_code","cuisine","group_outlets","permit_date"],
 "inspections":["inspection_id","est_id","inspection_date","inspection_type","action","score","grade",
                "grade_imputed","year_no","month_no","day_no"],
 "violations":["violation_id","inspection_id","violation_code"]}

def export_tables(tables, path):
    path=Path(path); path.mkdir(parents=True,exist_ok=True)
    out={k:v.copy() for k,v in tables.items()}
    i=out["inspections"]
    i["year_no"]=i.inspection_date.dt.year
    i["month_no"]=i.inspection_date.dt.month
    i["day_no"]=i.inspection_date.map(pd.Timestamp.toordinal)
    i["inspection_date"]=i.inspection_date.dt.strftime("%Y-%m-%d")
    out["establishments"]["permit_date"]=out["establishments"].permit_date.dt.strftime("%Y-%m-%d")
    for name,cols in FIELDS.items():
        out[name][cols].to_csv(path/(name+".csv"),index=False)

def load_database(data,schema,database):
    con=sqlite3.connect(database)
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript(Path(schema).read_text(encoding="utf-8"))
    for name,cols in FIELDS.items():
        df=pd.read_csv(Path(data)/(name+".csv"),dtype=str,keep_default_na=False)
        df=df[cols].replace("",None)
        for col in ["is_critical","grade_imputed"]:
            if col in df:
                df[col]=df[col].map(lambda v:1 if str(v).lower() in ("true","1") else 0)
        numeric={"points","group_outlets","score","year_no","month_no","day_no","is_critical","grade_imputed"}
        for col in set(cols)&numeric:
            df[col]=pd.to_numeric(df[col],errors="coerce")
        rows=df.astype(object).where(pd.notna(df),None).values.tolist()
        sql=f"INSERT INTO {name} ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})"
        con.executemany(sql,rows)
    con.commit()
    assert not con.execute("PRAGMA foreign_key_check").fetchall()
    return con

def run_queries(con,query_file):
    text=Path(query_file).read_text(encoding="utf-8")
    results={}
    for block in text.split("-- Q")[1:]:
        title,sql=block.split("\n",1)
        sql=sql.strip().rstrip(";")
        if title.startswith("11 ") and sqlite3.sqlite_version_info < (3,39,0):
            sql="""SELECT e.est_id,e.borough FROM establishments e
            LEFT JOIN inspections i ON i.est_id=e.est_id AND i.year_no=2025
            AND i.inspection_type LIKE '%initial%' WHERE i.inspection_id IS NULL"""
        results[title.strip()]=pd.read_sql_query(sql,con)
    return results

def cross_check(con):
    i=pd.read_sql_query("SELECT * FROM inspections",con)
    initial=i[i.inspection_type.str.contains("initial",na=False)]
    n=con.execute("SELECT COUNT(*) FROM inspections WHERE inspection_type LIKE '%initial%'").fetchone()[0]
    avg=con.execute("SELECT AVG(score) FROM inspections WHERE inspection_type LIKE '%initial%'").fetchone()[0]
    repeats=con.execute("""SELECT COUNT(*) FROM (SELECT est_id FROM inspections
       WHERE inspection_type LIKE '%initial%' AND score>=28 GROUP BY est_id HAVING COUNT(*)>=2) x""").fetchone()[0]
    assert n==len(initial)
    assert np.isclose(avg,initial.score.mean(),equal_nan=True) if avg is not None else initial.score.isna().all()
    expected=int(initial[initial.score>=28].groupby("est_id").size().ge(2).sum())
    assert repeats==expected
    return {"initial_visits":n,"mean_initial_score":avg,"repeat_C_establishments":repeats}

def append_results(readme,results,checks):
    path=Path(readme)
    original=path.read_text(encoding="utf-8")
    marker="<!-- SQL RESULTS -->"
    original=original.split(marker)[0].rstrip()
    sections=[marker,"## Commissioner briefing draft","",
              "Review these figures and rewrite the briefing in your own words.",""]
    n=checks["initial_visits"]
    mean=checks["mean_initial_score"]
    monthly=results["07 monthly seasonality"].dropna(subset=["mean_score"])
    borough=results["06 score bands by borough"]
    follow=results["23 follow-up gap among eligible poor initial visits"].iloc[0]
    seasons=monthly[monthly.month_no.isin([6,7,8])]
    other=monthly[~monthly.month_no.isin([6,7,8])]
    summer=float((seasons.mean_score*seasons.n).sum()/seasons.n.sum()) if seasons.n.sum() else np.nan
    rest=float((other.mean_score*other.n).sum()/other.n.sum()) if other.n.sum() else np.nan
    sections += [
        f"- The records contain {n:,} initial visits, with a mean score of {mean:.1f}." if mean is not None else "- No initial scores were available.",
        f"- Borough C-band shares range from {borough.c_pct.min():.1f}% to {borough.c_pct.max():.1f}%. Inspection mix can affect this comparison.",
        f"- The mean initial score is {summer:.1f} in June–August and {rest:.1f} in other months.",
        f"- {checks['repeat_C_establishments']:,} establishments have at least two C-band initial visits in the records.",
        f"- The priority list contains {len(results['21 priority top 20']):,} establishments. Review recent scores and closure history before scheduling visits.",
        f"- Among {int(follow.poor_eligible):,} eligible poor initial visits, {int(follow.followed_up) if pd.notna(follow.followed_up) else 0:,} had a recorded re-inspection within 60 days.",
        "- These records cannot establish that a cuisine or neighbourhood causes poor outcomes.",
        "- The data is synthetic, and inspection selection may affect the observed patterns.","",
        "## Executed SQLite results","",f"Cross-checks: {checks}",""]
    for title,frame in results.items():
        sections += [f"### {title}","","\x60\x60\x60text",frame.to_string(index=False),"\x60\x60\x60",""]
    path.write_text(original+"\n\n"+"\n".join(sections),encoding="utf-8")
