"""Vectorised cleaning, quality log and analysis features."""
from pathlib import Path
import numpy as np
import pandas as pd
import foodsafety as core

def read_raw(path):
    return {name:pd.read_csv(Path(path)/(name+".csv"),dtype=str,keep_default_na=False)
            for name in core.FILES}

def quality_log(raw):
    rows=[]
    def add(table,issue,mask,handling):
        rows.append((table,issue,int(mask.sum()),handling))
    e,i,v,c=(raw[n] for n in core.FILES)
    for col in ["borough","cuisine","zip_code","permit_date","group_outlets"]:
        add("establishments","blank "+col,e[col].str.strip().eq(""),"Unknown or missing")
    add("establishments","duplicate ID",e.est_id.duplicated(),"Keep first")
    add("establishments","noncanonical ZIP",~e.zip_code.str.fullmatch(r"\d{5}"),"Normalise or flag")
    add("establishments","borough spelling",e.borough.map(core.tidy_text).ne(e.borough),"Canonical mapping")
    add("establishments","cuisine spelling",e.cuisine.map(core.tidy_text).ne(e.cuisine),"Canonical mapping")
    add("inspections","duplicate ID",i.inspection_id.duplicated(),"Keep first")
    add("inspections","duplicate visit",i.duplicated(["est_id","inspection_date","inspection_type"]),"Normalise then deduplicate")
    add("inspections","orphan establishment",~i.est_id.isin(e.est_id),"Drop")
    add("inspections","placeholder date",i.inspection_date.map(core.clean_date).isna(),"Drop invalid dates")
    add("inspections","untrusted score",i.score.map(core.clean_score).isna(),"Recompute when complete")
    add("inspections","missing or invalid grade",i.grade.map(core.clean_grade).isna(),"Flag and derive where possible")
    add("inspections","pending grade",i.grade.map(core.clean_grade).isin(["Z","P"]),"Preserve pending")
    add("violations","duplicate ID",v.violation_id.duplicated(),"Keep first")
    add("violations","orphan visit",~v.inspection_id.isin(i.inspection_id),"Drop")
    add("violations","unknown code",~v.violation_code.str.strip().str.upper().isin(c.violation_code.str.strip().str.upper()),"Retain as unknown")
    add("violations","invalid critical flag",~v.critical_flag.str.strip().str.lower().isin(["true","false","1","0","yes","no","y","n"]),"Use lookup")
    add("violation_codes","duplicate code",c.violation_code.str.strip().str.upper().duplicated(),"Keep first")
    add("violation_codes","invalid points",c.points.map(core.clean_score).isna(),"Unknown score")
    return pd.DataFrame(rows,columns=["table","issue","rows","handling"])

def parse_dates(s):
    text=s.str.strip()
    result=pd.Series(pd.NaT,index=s.index,dtype="datetime64[ns]")
    for fmt in ["%Y-%m-%d","%m/%d/%Y","%m/%d/%y","%Y/%m/%d","%Y-%m-%d %H:%M:%S","%d-%b-%Y"]:
        mask=result.isna()
        result.loc[mask]=pd.to_datetime(text[mask],format=fmt,errors="coerce")
    return result.mask(result.eq(pd.Timestamp("1900-01-01")))

def clean_frames(raw):
    e,i,v,c=(raw[n].copy() for n in core.FILES)
    audit=[]
    def drop(frame,mask,name):
        audit.append((name,int(mask.sum())))
        return frame.loc[~mask].copy()
    for frame,cols in [(e,["est_id"]),(i,["inspection_id","est_id"]),
                       (v,["violation_id","inspection_id","violation_code"]),
                       (c,["violation_code"])]:
        for col in cols:
            frame[col]=frame[col].str.strip()
    v["violation_code"]=v.violation_code.str.upper().replace("","__UNKNOWN__")
    c["violation_code"]=c.violation_code.str.upper()
    e=drop(e,e.est_id.eq("")|e.est_id.duplicated(),"establishment ID")
    bm=core.canonical_map(e.borough.tolist(),5)
    cm=core.canonical_map(e.cuisine.tolist(),36)
    for col,mapping in [("borough",bm),("cuisine",cm)]:
        e[col]=e[col].map(lambda x:core.tidy_text(x).casefold()).map(mapping).fillna("Unknown")
    e["zip_code"]=e.zip_code.map(core.clean_zip)
    e["permit_date"]=parse_dates(e.permit_date)
    e["group_outlets"]=pd.to_numeric(e.group_outlets,errors="coerce").where(lambda x:(x>=1)&(x%1==0))
    prefix=e[e.zip_code.notna() & e.borough.ne("Unknown")].assign(prefix=lambda x:x.zip_code.str[:3])
    majority=(prefix.groupby(["prefix","borough"]).size().rename("n").reset_index()
              .sort_values(["n","borough"],ascending=[False,True]).drop_duplicates("prefix")
              .set_index("prefix").borough)
    expected=e.zip_code.str[:3].map(majority)
    e["zip_borough_mismatch"]=expected.notna() & e.borough.ne("Unknown") & e.borough.ne(expected)
    c=drop(c,c.violation_code.eq("")|c.violation_code.duplicated(),"code lookup")
    c["points"]=pd.to_numeric(c.points,errors="coerce").where(lambda x:x.between(0,core.MAX_SCORE)&(x%1==0))
    c["is_critical"]=c.is_critical.map(core.clean_bool)
    i=drop(i,i.inspection_id.eq("")|i.inspection_id.duplicated(),"inspection ID")
    i["inspection_date"]=parse_dates(i.inspection_date)
    i["inspection_type"]=i.inspection_type.map(core.tidy_text).str.casefold()
    i=drop(i,i.inspection_date.isna(),"inspection date")
    i=drop(i,~i.est_id.isin(e.est_id),"inspection orphan")
    i=drop(i,i.duplicated(["est_id","inspection_date","inspection_type"]),"same visit")
    i["score"]=i.score.map(core.clean_score)
    i["grade"]=i.grade.map(core.clean_grade)
    v=drop(v,v.violation_id.eq("")|v.violation_id.duplicated(),"violation ID")
    v=drop(v,~v.inspection_id.isin(i.inspection_id),"violation orphan")
    unknown=sorted(set(v.violation_code)-set(c.violation_code))
    if unknown:
        c=pd.concat([c,pd.DataFrame({"violation_code":unknown,"description":"Unknown",
                    "category":"Unknown","is_critical":False,"points":np.nan})],ignore_index=True)
    v=v.drop(columns=["critical_flag"],errors="ignore").merge(
        c[["violation_code","points","is_critical","category"]],on="violation_code",how="left",validate="many_to_one")
    agg=v.groupby("inspection_id").agg(violation_count=("violation_id","size"),
        critical_count=("is_critical","sum"),point_sum=("points","sum"),known=("points","count"))
    i=i.merge(agg,on="inspection_id",how="left",validate="one_to_one")
    complete=i.violation_count.notna() & i.known.eq(i.violation_count) & i.point_sum.le(core.MAX_SCORE)
    i["score_disagreement"]=i.score.notna() & complete & i.score.ne(i.point_sum)
    i["score_repaired"]=i.score.isna() & complete
    i["score"]=i.score.where(~i.score_repaired,i.point_sum)
    i[["violation_count","critical_count"]]=i[["violation_count","critical_count"]].fillna(0).astype(int)
    i["grade_imputed"]=i.grade.isna()
    pre=i.inspection_type.str.contains("pre-permit|pre permit",regex=True,na=False)
    initial=i.inspection_type.str.contains("initial",na=False)
    derived=np.select([pre,initial & i.score.ge(14),i.score.le(13),i.score.le(27),i.score.notna()],
                      ["N","Z","A","B","C"],default="")
    i["grade"]=i.grade.where(~i.grade_imputed,pd.Series(derived,index=i.index).replace("","Unknown"))
    return {"establishments":e,"inspections":i,"violations":v,"violation_codes":c},pd.DataFrame(audit,columns=["step","removed"])

def features(tables):
    e,i,v,c=(tables[n] for n in core.FILES)
    base=i.merge(e,on="est_id",how="left",validate="many_to_one")
    assert len(base)==len(i)
    wide=v.pivot_table(index="inspection_id",columns="category",values="violation_id",aggfunc="count",fill_value=0)
    base=base.merge(wide.add_prefix("violation_cat_"),on="inspection_id",how="left",validate="one_to_one")
    base=base.sort_values(["est_id","inspection_date","inspection_id"]).reset_index(drop=True)
    base["days_since_previous"]=base.groupby("est_id").inspection_date.diff().dt.days
    initial=base.inspection_type.str.contains("initial",na=False)
    hist=base.loc[initial,["inspection_id","est_id","score"]].copy()
    hist["previous_initial_score"]=hist.groupby("est_id").score.shift()
    hist["poor"]=hist.score.ge(14).astype(int)
    hist["earlier_poor"]=hist.groupby("est_id").poor.cumsum()-hist.poor
    base=base.merge(hist[["inspection_id","previous_initial_score","earlier_poor"]],on="inspection_id",how="left",validate="one_to_one")
    base["repeat_offender"]=base.earlier_poor.ge(2)
    base["size_band"]=pd.cut(base.group_outlets,[0,1,5,np.inf],labels=["Independent","Small group","Chain"])
    return base,wide
