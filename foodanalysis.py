"""Descriptive analysis and a time-split, rule-based back-test."""
import numpy as np
import pandas as pd
import foodframes as ff

def initial_rows(base):
    return base[base.inspection_type.str.contains("initial",na=False)].copy()

def funnel(base):
    a=initial_rows(base)
    a=a[a.inspection_date <= pd.Timestamp("2025-12-31")-pd.Timedelta(days=60)]
    poor=a[a.score.ge(14)]
    re=base[base.inspection_type.str.contains("re.?inspect|revisit",regex=True,na=False)]
    pairs=poor[["inspection_id","est_id","inspection_date"]].merge(
        re[["est_id","inspection_date","score"]],on="est_id",suffixes=("_initial","_re"))
    pairs["gap"]=(pairs.inspection_date_re-pairs.inspection_date_initial).dt.days
    pairs=pairs[pairs.gap.between(1,60)].sort_values(["inspection_id","gap"])
    first=pairs.drop_duplicates("inspection_id")
    n=[len(a),len(poor),len(first),int(first.score.le(13).sum())]
    out=pd.DataFrame({"stage":["Eligible initial","Score 14+","Re-inspected in 60 days","First re-inspection A"],"count":n})
    out["conversion"]=out["count"].div(out["count"].shift())
    return out

def fairness(base):
    a=initial_rows(base).dropna(subset=["score"]).copy()
    cells=a.groupby(["borough","cuisine"],as_index=False).agg(n=("score","size"),mean=("score","mean"))
    small=cells.sort_values("mean",ascending=False).head(20)
    filtered=cells[cells.n>=30].sort_values("mean",ascending=False).head(20)
    mix=a.groupby(["cuisine","size_band"],observed=True).score.mean().rename("expected")
    a=a.join(mix,on=["cuisine","size_band"])
    city=a.score.mean()
    a["expected"]=a.expected.fillna(city)
    borough=a.groupby("borough",as_index=False).agg(n=("score","size"),observed=("score","mean"),expected=("expected","mean"))
    borough["observed_gap"]=borough.observed-city
    borough["mix_gap"]=borough.expected-city
    borough["residual_gap"]=borough.observed-borough.expected
    borough["mix_share_of_gap"]=borough.mix_gap.div(borough.observed_gap.where(borough.observed_gap.abs()>1e-9))
    return small,filtered,borough

def backtest(base,seed=42):
    a=initial_rows(base)
    train=a[a.inspection_date.between("2022-01-01","2024-12-31")].dropna(subset=["score"])
    test=(a[a.inspection_date.between("2025-01-01","2025-12-31")]
          .sort_values(["inspection_date","inspection_id"]).drop_duplicates("est_id"))
    own=train.groupby("est_id").score.mean()
    cuisine=train.groupby("cuisine").score.mean()
    fallback=train.score.mean()
    test=test.copy()
    test["history"]=test.est_id.map(own).fillna(fallback)
    test["cuisine_rule"]=test.cuisine.map(cuisine).fillna(fallback)
    test["size_rule"]=test.group_outlets.fillna(0)
    rng=np.random.default_rng(seed)
    test["random_rule"]=rng.random(len(test))
    test["tie"]=rng.random(len(test))
    test=test.dropna(subset=["score"])
    k=int(np.ceil(.2*len(test)))
    results=[]
    lists={}
    for rule in ["history","cuisine_rule","size_rule","random_rule"]:
        top=test.sort_values([rule,"tie"],ascending=False).head(k)
        lists[rule]=top[["est_id",rule,"score"]]
        poor=test.score.ge(14)
        severe=test.score.ge(28)
        results.append({"rule":rule,"eligible":len(test),"selected":k,
            "poor_base_rate":poor.mean(),"C_base_rate":severe.mean(),
            "poor_capture":top.score.ge(14).sum()/poor.sum() if poor.sum() else np.nan,
            "C_capture":top.score.ge(28).sum()/severe.sum() if severe.sum() else np.nan})
    return pd.DataFrame(results),lists

def briefing(base):
    """Numeric draft for review using the actual snapshot."""
    a=initial_rows(base).dropna(subset=["score"])
    back,_=backtest(base)
    f=funnel(base)
    _,_,mix=fairness(base)
    summer=a.inspection_date.dt.month.isin([6,7,8])
    best=back.sort_values("C_capture",ascending=False).iloc[0]
    return [
        f"The snapshot contains {len(a):,} scored initial visits, averaging {a.score.mean():.1f} points.",
        f"Borough means span {mix.observed.min():.1f} to {mix.observed.max():.1f}. Review the mix-adjusted gaps before interpreting differences.",
        f"June–August initial scores average {a.loc[summer,'score'].mean():.1f}, compared with {a.loc[~summer,'score'].mean():.1f} in other months.",
        f"The best observed C-level capture was {best.C_capture:.1%} for {best.rule}, compared with a top-20% selection share of {best.selected/best.eligible:.1%}.",
        f"Of {int(f.loc[1,'count']):,} eligible poor initial visits, {int(f.loc[2,'count']):,} had a recorded re-inspection within 60 days.",
        "Use recent inspection history as one input for scheduling and review cases with incomplete records.",
        "Do not treat cuisine or borough as a cause of unsafe practice. Small groups and inspection selection can distort comparisons.",
        "The data is synthetic and the back-test includes only establishments observed in 2025."]

def charts(base,violations,out):
    import matplotlib.pyplot as plt
    import seaborn as sns
    from pathlib import Path
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    a=initial_rows(base).dropna(subset=["score"]).copy()
    sns.set_theme(style="whitegrid")
    notes=[]
    def save(name,description):
        plt.tight_layout()
        plt.savefig(out/(name+".png"),dpi=140)
        plt.close()
        notes.append((name,description))
    fig,ax=plt.subplots()
    ax.hist(a.score,bins=35)
    ax.axvline(13.5,color="orange",label="A/B")
    ax.axvline(27.5,color="red",label="B/C")
    ax.set(title="Initial inspection scores",xlabel="Score",ylabel="Visits")
    ax.legend()
    save("01_scores",f"The median initial score is {a.score.median():.1f}. A histogram shows the distribution across grade bands.")
    a["month"]=a.inspection_date.dt.month
    month=a.groupby("month").score.agg(["mean","std","count"])
    fig,ax=plt.subplots()
    err=1.96*month["std"]/np.sqrt(month["count"])
    ax.plot(month.index,month["mean"])
    ax.fill_between(month.index,month["mean"]-err,month["mean"]+err,alpha=.2)
    ax.set(title="Initial scores by month",xlabel="Month",ylabel="Mean score")
    save("02_month",f"Monthly means range from {month['mean'].min():.1f} to {month['mean'].max():.1f}. A line shows seasonal changes, with approximate 95% intervals.")
    summer=violations.merge(a[["inspection_id","month"]],on="inspection_id",how="inner")
    summer["season"]=np.where(summer.month.isin([6,7,8]),"Summer","Other")
    print("Violation category share by season")
    seasonal=pd.crosstab(summer.season,summer.category,normalize="index")
    print(seasonal)
    if {"Summer","Other"}.issubset(seasonal.index):
        print("Largest summer share increases", (seasonal.loc["Summer"]-seasonal.loc["Other"]).sort_values(ascending=False).head())
    heat=a.pivot_table(index="borough",columns="cuisine",values="score",aggfunc="mean",observed=True)
    n=a.pivot_table(index="borough",columns="cuisine",values="score",aggfunc="count",observed=True)
    plt.figure(figsize=(16,6))
    sns.heatmap(heat,mask=n.lt(30)|n.isna(),cmap="YlOrRd")
    plt.title("Mean initial score by borough and cuisine, n ≥ 30")
    plt.xlabel("Cuisine"); plt.ylabel("Borough")
    save("03_heatmap",f"{int((n>=30).sum().sum())} cells meet the minimum sample size. A heatmap makes group patterns visible while masking small cells.")
    crit=violations.groupby(["category","is_critical"]).size().unstack(fill_value=0)
    crit.plot.bar(title="Citations by category and critical flag",ylabel="Citations",xlabel="Category")
    save("04_critical",f"The largest category has {int(crit.sum(axis=1).max()):,} citations. Grouped bars compare critical and non-critical counts.")
    top_codes=violations.violation_code.value_counts().head(10)
    top_codes.sort_values().plot.barh(title="Most cited violation codes",xlabel="Citations",ylabel="Code")
    save("04b_codes",f"The leading code has {int(top_codes.iloc[0]):,} citations. Horizontal bars compare the most frequent codes.")
    plt.figure()
    sns.boxplot(data=a,x="size_band",y="score")
    plt.title("Initial scores by business size"); plt.xlabel("Size band"); plt.ylabel("Score")
    save("05_size",f"Size-band medians range from {a.groupby('size_band',observed=True).score.median().min():.1f} to {a.groupby('size_band',observed=True).score.median().max():.1f}. Box plots compare spread and medians.")
    plt.figure()
    sns.scatterplot(data=a,x="previous_initial_score",y="score",alpha=.25)
    plt.title("Previous and current initial scores"); plt.xlabel("Previous initial score"); plt.ylabel("Current score")
    save("06_history",f"{a.previous_initial_score.notna().sum():,} visits have a previous initial score. A scatter plot shows the association between paired scores.")
    funnel=a.groupby("cuisine").score.agg(["mean","count"])
    city=a.score.mean(); sd=a.score.std()
    fig,ax=plt.subplots()
    ax.scatter(funnel["count"],funnel["mean"])
    x=np.linspace(max(1,funnel["count"].min()),max(2,funnel["count"].max()),200)
    ax.plot(x,city+1.96*sd/np.sqrt(x),color="red")
    ax.plot(x,city-1.96*sd/np.sqrt(x),color="red")
    ax.axhline(city,color="black")
    ax.set(title="Cuisine means and approximate control limits",xlabel="Initial visits",ylabel="Mean score")
    save("07_funnel",f"The city mean is {city:.1f}. A funnel plot shows how expected sampling variation narrows as sample size increases.")
    cols=["score","violation_count","critical_count","previous_initial_score","earlier_poor","group_outlets","days_since_previous"]
    corr=a[cols].corr()
    plt.figure(figsize=(9,7))
    sns.heatmap(corr,annot=True,fmt=".2f",center=0,cmap="coolwarm")
    plt.title("Initial inspection correlations")
    save("08_correlations","The heatmap compares linear associations. Score and citation counts are partly related by construction.")
    return notes,corr
