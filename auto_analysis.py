"""
auto_analysis.py  -  ניתוח אוטומטי מלא + דו"ח מסכם בעברית
===========================================================

מריץ לבד את כל 5 השלבים של בניית מודל, לכל משתנה מטרה (לידה מוקדמת ומשקל לידה נמוך):

  1. בחירת משתנים: בדיקת הסרה (Drop-one) ובנייה הדרגתית (Forward selection) + גרף "כמה משתנים צריך"
  2. הנדסת משתנים: יוצר משתנים חדשים (קבוצות גיל/BMI, שילובים) ובודק אם כל אחד עוזר
  3. כוונון מודלים: מחפש את ההיפר-פרמטרים הטובים ביותר לכל מודל עם אימות צולב (Cross-Validation)
  4. בחירת סף: טבלת פשרות בין Recall ל-Precision
  5. בדיקה סופית: פעם אחת בלבד, על סט שהמודל לא ראה אף פעם

רק משתנים שידועים בטרימסטר הראשון (timing="early" ב-natality_schema.py) משתתפים. אין דליפת מידע.

שימוש:
    python auto_analysis.py                       # ברירת מחדל: מחפש את קובץ הנתונים לבד
    python auto_analysis.py --data nataly2025.parquet --sample 150000
    python auto_analysis.py --fast                # גרסה מהירה (כ-3 דקות) לבדיקה
התוצר: auto_report.html (פותחים בדפדפן) + auto_report.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import features_config as cfg
import natality_schema as sch
from natality_schema import FIELDS, TARGETS

BLUE, ORANGE, AQUA, YELLOW, GRAY, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c", "#ec4647"
SEED = 42

# ---------------------------------------------------------------------------
# הנדסת משתנים: כל משתנה חדש = (שם בעברית, הסבר, פונקציה, האם קטגוריאלי)
# ---------------------------------------------------------------------------
def _f(df, c):
    return df[c] if c in df else pd.Series(np.nan, index=df.index)


ENGINEERED = {
    "FIRST_BIRTH": ("לידה ראשונה", "האם זו הלידה הראשונה של האם (אין היסטוריה מיילדותית).",
                    lambda d: (_f(d, "LBO_REC") == 1).astype(float), False),
    "PRIOR_TERM_OK": ("לידה קודמת תקינה", "שילוב: ילדה בעבר (לא לידה ראשונה) ולא הייתה לה לידה מוקדמת. 'היסטוריה טובה' היא מידע מרגיע.",
                      lambda d: ((_f(d, "LBO_REC") > 1) & (_f(d, "RF_PPTERM") == 0)).astype(float), False),
    "AGE_CAT": ("קבוצת גיל", "גיל בקטגוריות: מתחת ל-20, 20-34, 35-39, 40+. הסיכון עולה בקצוות ולא בקו ישר.",
                lambda d: pd.cut(_f(d, "MAGER"), [0, 19, 34, 39, 99], labels=False).astype(float), True),
    "AGE_EXTREME": ("גיל קיצוני", "האם צעירה מ-20 או בת 35 ומעלה (קשר בצורת U).",
                    lambda d: ((_f(d, "MAGER") < 20) | (_f(d, "MAGER") >= 35)).astype(float), False),
    "BMI_CAT": ("קבוצת BMI", "BMI לפי קטגוריות ארגון הבריאות העולמי: תת-משקל, תקין, עודף, השמנה 1/2/3.",
                lambda d: pd.cut(_f(d, "BMI"), [0, 18.5, 25, 30, 35, 40, 99], labels=False, right=False).astype(float), True),
    "BMI_EXTREME": ("BMI קיצוני", "תת-משקל (מתחת ל-18.5) או השמנה של 35 ומעלה.",
                    lambda d: ((_f(d, "BMI") < 18.5) | (_f(d, "BMI") >= 35)).astype(float).where(_f(d, "BMI").notna()), False),
    "SMOKE_CONT": ("המשיכה לעשן", "עישנה לפני ההיריון וגם בטרימסטר הראשון.",
                   lambda d: ((_f(d, "CIG_0") > 0) & (_f(d, "CIG_1") > 0)).astype(float), False),
    "SMOKE_QUIT": ("הפסיקה לעשן", "עישנה לפני ההיריון והפסיקה בטרימסטר הראשון.",
                   lambda d: ((_f(d, "CIG_0") > 0) & (_f(d, "CIG_1") == 0)).astype(float), False),
    "SHORT_INTERVAL": ("מרווח קצר בין היריונות", "פחות משנתיים מההיריון הקודם (הקבוצה הנמוכה של ILP_R).",
                       lambda d: (_f(d, "ILP_R") == 1).astype(float), False),
    "FATHER_UNKNOWN": ("אב לא רשום", "גיל האב חסר בתעודה. חוסר כמידע: לרוב מעיד על מצב חברתי.",
                       lambda d: _f(d, "FAGECOMB").isna().astype(float), False),
    "CHRONIC_ANY": ("מחלה כרונית כלשהי", "סוכרת או יתר לחץ דם לפני ההיריון.",
                    lambda d: ((_f(d, "RF_PDIAB") == 1) | (_f(d, "RF_PHYPE") == 1)).astype(float), False),
    "LOW_SES": ("מצב סוציו-אקונומי נמוך", "Medicaid או WIC.",
                lambda d: ((_f(d, "PAY") == 1) | (_f(d, "WIC") == 1)).astype(float), False),
}


def he(c: str) -> str:
    if c in FIELDS:
        return FIELDS[c]["he"]
    if c in ENGINEERED:
        return ENGINEERED[c][0] + " (חדש)"
    return c


def is_cat(c: str) -> bool:
    if c in FIELDS:
        return FIELDS[c]["kind"] == "cat"
    return ENGINEERED.get(c, (None, None, None, False))[3]


# ---------------------------------------------------------------------------
# מודלים
# ---------------------------------------------------------------------------
def hgb(**kw):
    # הגדרות שמרניות (רגולריזציה) כדי שהבחירה לא תושפע מרעש
    p = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0,
             random_state=0)
    p.update(kw)
    return HistGradientBoostingClassifier(**p)


def prep(feats):
    cat = [f for f in feats if is_cat(f)]
    num = [f for f in feats if f not in cat]
    steps = []
    if num:
        steps.append(("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                                       ("sc", StandardScaler())]), num))
    if cat:
        steps.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                       ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=0.002))]), cat))
    return ColumnTransformer(steps)


def make_model(kind: str, feats: list[str], **kw):
    if kind == "hgb":
        return hgb(categorical_features=[is_cat(f) for f in feats], **kw)
    if kind == "lr":
        return Pipeline([("prep", prep(feats)), ("m", LogisticRegression(max_iter=2000, **kw))])
    if kind == "rf":
        return Pipeline([("prep", prep(feats)), ("m", RandomForestClassifier(n_jobs=-1, random_state=0, **kw))])
    if kind == "dt":
        return Pipeline([("prep", prep(feats)), ("m", DecisionTreeClassifier(random_state=0, **kw))])
    raise ValueError(kind)


def cv_auc(X, y, feats, kind="hgb", folds=3, **kw):
    skf = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    aucs = []
    for tr, te in skf.split(X, y):
        m = make_model(kind, feats, **kw)
        m.fit(X.iloc[tr][feats], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X.iloc[te][feats])[:, 1]))
    return float(np.mean(aucs)), float(np.std(aucs))


# ---------------------------------------------------------------------------
# שלבי הניתוח
# ---------------------------------------------------------------------------
def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def step1_selection(X, y, cands, folds):
    log("  שלב 1א: בדיקת הסרה (Drop-one)")
    full, full_sd = cv_auc(X, y, cands, folds=folds)
    drop = []
    for f in cands:
        a, _ = cv_auc(X, y, [c for c in cands if c != f], folds=folds)
        drop.append({"feature": f, "drop": full - a})
    drop = pd.DataFrame(drop).sort_values("drop", ascending=False)

    log("  שלב 1ב: בנייה הדרגתית (Forward selection)")
    chosen, curve, remaining = [], [], list(cands)
    best_so_far, stall = 0.5, 0
    while remaining:
        scores = {f: cv_auc(X, y, chosen + [f], folds=folds)[0] for f in remaining}
        f_best = max(scores, key=scores.get)
        chosen.append(f_best)
        remaining.remove(f_best)
        curve.append({"k": len(chosen), "feature": f_best, "auc": scores[f_best]})
        log(f"    {len(chosen):2d}. +{f_best:<12} AUC={scores[f_best]:.4f}")
        stall = stall + 1 if scores[f_best] - best_so_far < 0.0005 else 0
        best_so_far = max(best_so_far, scores[f_best])
        if stall >= 3:  # שלוש הוספות ברצף בלי שיפור: מוסיפים את השאר לפי סדר החשיבות רק כדי להשלים את הגרף
            for f in [r for r in drop["feature"] if r in remaining]:
                chosen.append(f)
                curve.append({"k": len(chosen), "feature": f, "auc": np.nan, "filled": True})
            break
    curve = pd.DataFrame(curve)
    if curve["auc"].isna().any():
        curve.loc[curve["auc"].isna(), "auc"] = full  # המשך הגרף: כל המשתנים יחד
    best = curve["auc"].max()
    k_rec = int(curve.loc[curve["auc"] >= best - 0.003, "k"].min())  # המספר הקטן ביותר שקרוב (0.003) למקסימום
    selected = list(curve["feature"].iloc[:k_rec])
    return dict(full_auc=full, full_sd=full_sd, drop=drop, curve=curve, k_rec=k_rec, selected=selected)


def step2_engineering(X, y, base, folds):
    log("  שלב 2: הנדסת משתנים")
    base_hgb, _ = cv_auc(X, y, base, "hgb", folds)
    base_lr, _ = cv_auc(X, y, base, "lr", folds)
    rows = []
    for e in ENGINEERED:
        if X[e].nunique(dropna=True) < 2:
            continue
        a_h, _ = cv_auc(X, y, base + [e], "hgb", folds)
        a_l, _ = cv_auc(X, y, base + [e], "lr", folds)
        rows.append({"feature": e, "d_hgb": a_h - base_hgb, "d_lr": a_l - base_lr})
    eng = pd.DataFrame(rows).sort_values("d_hgb", ascending=False)
    keep = list(eng.loc[(eng["d_hgb"] > 0.001) | (eng["d_lr"] > 0.002), "feature"])
    final = base + keep
    after_hgb = cv_auc(X, y, final, "hgb", folds)[0] if keep else base_hgb
    after_lr = cv_auc(X, y, final, "lr", folds)[0] if keep else base_lr
    return dict(table=eng, keep=keep, final=final, base_hgb=base_hgb, base_lr=base_lr,
                after_hgb=after_hgb, after_lr=after_lr)


GRIDS = {
    "lr": ("רגרסיה לוגיסטית", {"m__C": [0.01, 0.1, 1.0, 10.0]}),
    "dt": ("עץ החלטה", {"m__max_depth": [4, 6, 8, 12], "m__min_samples_leaf": [50, 300, 1000]}),
    "rf": ("Random Forest", {"m__max_depth": [8, 12, 16], "m__min_samples_leaf": [20, 100]}),
    "hgb": ("Gradient Boosting", {"learning_rate": [0.03, 0.1], "max_depth": [3, 5, 8]}),
}


def step3_tuning(X, y, feats, folds, rf_trees):
    log("  שלב 3: כוונון היפר-פרמטרים")
    res = {}
    for kind, (name, grid) in GRIDS.items():
        t0 = time.time()
        kw = {"n_estimators": rf_trees} if kind == "rf" else ({"max_iter": 300} if kind == "hgb" else {})
        base = make_model(kind, feats, **kw)
        gs = GridSearchCV(base, grid, scoring="roc_auc", cv=StratifiedKFold(folds, shuffle=True, random_state=SEED),
                          n_jobs=1 if kind == "rf" else -1)
        gs.fit(X[feats], y)
        i = gs.best_index_
        res[kind] = dict(name=name, best_params={k.replace("m__", ""): v for k, v in gs.best_params_.items()},
                         cv_auc=float(gs.best_score_), cv_sd=float(gs.cv_results_["std_test_score"][i]),
                         n_combos=len(gs.cv_results_["params"]), secs=time.time() - t0,
                         estimator=gs.best_estimator_)
        log(f"    {name}: AUC={gs.best_score_:.4f}  {gs.best_params_}  ({time.time() - t0:.0f} שנ')")
    best_kind = max(res, key=lambda k: res[k]["cv_auc"])
    # כלל אצבע: אם הרגרסיה הלוגיסטית קרובה מאוד למנצח, ממליצים עליה (פשוטה וקלה להסבר)
    simple_ok = res["lr"]["cv_auc"] >= res[best_kind]["cv_auc"] - 0.005
    return res, best_kind, simple_ok


def threshold_table(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    rows = []
    for target_rec in [0.3, 0.5, 0.6, 0.7, 0.8, 0.9]:
        idx = np.where(rec[:-1] >= target_rec)[0]
        if len(idx) == 0:
            continue
        i = idx[-1]
        t = thr[i]
        flagged = (p >= t).mean()
        rows.append({"recall": rec[i], "precision": prec[i], "threshold": t, "flagged": flagged,
                     "nns": 1 / prec[i] if prec[i] > 0 else np.nan})
    return pd.DataFrame(rows)


def step4_threshold(est, X, y, feats, folds):
    log("  שלב 4: בחירת סף")
    oof = cross_val_predict(est, X[feats], y, cv=StratifiedKFold(folds, shuffle=True, random_state=SEED),
                            method="predict_proba")[:, 1]
    tbl = threshold_table(y, oof)
    rec_row = tbl.iloc[(tbl["recall"] - 0.6).abs().argmin()]
    order = np.argsort(-oof)
    dec = []
    for q in range(1, 11):
        top = order[: int(len(order) * q / 10)]
        dec.append({"top_pct": q * 10, "captured": y[top].sum() / y.sum(), "rate": y[top].mean()})
    return dict(table=tbl, rec=rec_row.to_dict(), deciles=pd.DataFrame(dec))


def bootstrap_ci(y, p, n=300):
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def step5_final(est, Xdev, ydev, Xte, yte, feats, thr, spec_feats):
    log("  שלב 5: בדיקה סופית על סט הבדיקה (פעם אחת)")
    est.fit(Xdev[feats], ydev)
    p = est.predict_proba(Xte[feats])[:, 1]
    base = make_model("lr", spec_feats, C=1.0).fit(Xdev[spec_feats], ydev)
    pb = base.predict_proba(Xte[spec_feats])[:, 1]
    pred = p >= thr
    tp = int((pred & (yte == 1)).sum()); fp = int((pred & (yte == 0)).sum())
    fn = int((~pred & (yte == 1)).sum()); tn = int((~pred & (yte == 0)).sum())
    return dict(auc=roc_auc_score(yte, p), ci=bootstrap_ci(yte, p), pr_auc=average_precision_score(yte, p),
                base_auc=roc_auc_score(yte, pb), base_pr=average_precision_score(yte, pb), prevalence=float(yte.mean()),
                cm=dict(tp=tp, fp=fp, fn=fn, tn=tn), recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1),
                p=p, pb=pb, y=yte)


# ---------------------------------------------------------------------------
# גרפים
# ---------------------------------------------------------------------------
def _style(fig, h=380, title=""):
    fig.update_layout(template="plotly_white", height=h, title=title, title_x=0.5, margin=dict(l=10, r=10, t=50, b=10),
                      font=dict(family="Arial", size=13), legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(0,0,0,.07)")
    fig.update_yaxes(automargin=True)
    html = fig.to_html(full_html=False, include_plotlyjs=False, config={"displayModeBar": False})
    return f'<div dir="ltr" style="direction:ltr">{html}</div>'


def fig_curve(s1):
    c = s1["curve"]
    fig = go.Figure(go.Scatter(x=c["k"], y=c["auc"], mode="lines+markers", line=dict(color=BLUE, width=2),
                               marker=dict(size=8), text=[he(f) for f in c["feature"]],
                               hovertemplate="%{x} משתנים<br>נוסף: %{text}<br>AUC=%{y:.4f}<extra></extra>"))
    fig.add_vline(x=s1["k_rec"], line_dash="dash", line_color=ORANGE,
                  annotation_text=f"מומלץ: {s1['k_rec']} משתנים")
    fig.update_xaxes(title="מספר משתנים", dtick=1)
    fig.update_yaxes(title="AUC (אימות צולב)")
    return _style(fig, 400, "כמה משתנים באמת צריך?")


def fig_drop(s1):
    d = s1["drop"].sort_values("drop")
    fig = go.Figure(go.Bar(x=d["drop"], y=[he(f) for f in d["feature"]], orientation="h",
                           marker_color=[BLUE if v > 0.001 else GRAY for v in d["drop"]],
                           hovertemplate="%{y}<br>ירידה ב-AUC: %{x:.4f}<extra></extra>"))
    fig.update_xaxes(title="כמה ה-AUC יורד כשמסירים את המשתנה")
    return _style(fig, max(380, 22 * len(d)), "בדיקת הסרה: מה קורה בלי כל משתנה?")


def fig_eng(s2):
    t = s2["table"].sort_values("d_hgb")
    names = [he(f) for f in t["feature"]]
    fig = go.Figure([go.Bar(x=t["d_lr"], y=names, orientation="h", name="רגרסיה לוגיסטית", marker_color=ORANGE),
                     go.Bar(x=t["d_hgb"], y=names, orientation="h", name="Gradient Boosting", marker_color=BLUE)])
    fig.add_vline(x=0, line_color=GRAY)
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="שינוי ב-AUC כשמוסיפים את המשתנה החדש")
    return _style(fig, max(400, 34 * len(t)), "הנדסת משתנים: מי עוזר ולמי?")


def fig_models(res):
    ks = sorted(res, key=lambda k: res[k]["cv_auc"])
    fig = go.Figure(go.Bar(x=[res[k]["cv_auc"] for k in ks], y=[res[k]["name"] for k in ks], orientation="h",
                           error_x=dict(type="data", array=[res[k]["cv_sd"] for k in ks]), marker_color=BLUE,
                           text=[f"{res[k]['cv_auc']:.3f}" for k in ks], textposition="outside"))
    lo = min(res[k]["cv_auc"] for k in ks) - 0.03
    fig.update_xaxes(range=[lo, max(res[k]["cv_auc"] for k in ks) + 0.02], title="AUC (אימות צולב, אחרי כוונון)")
    return _style(fig, 320, "השוואת מודלים אחרי כוונון")


def fig_threshold(s4):
    t = s4["table"]
    fig = go.Figure([go.Scatter(x=t["recall"], y=t["precision"], mode="lines+markers", name="Precision",
                                line=dict(color=ORANGE, width=2), marker=dict(size=9)),
                     go.Scatter(x=t["recall"], y=t["flagged"], mode="lines+markers", name="% מהנשים שמסומנות",
                                line=dict(color=BLUE, width=2), marker=dict(size=9))])
    fig.update_xaxes(title="Recall (כמה מהמקרים תופסים)", tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    return _style(fig, 380, "המחיר של לתפוס יותר מקרים")


def fig_deciles(s4):
    d = s4["deciles"]
    fig = go.Figure([go.Bar(x=[f"{v}%" for v in d["top_pct"]], y=d["captured"], marker_color=BLUE, name="המודל",
                            text=[f"{v:.0%}" for v in d["captured"]], textposition="outside"),
                     go.Scatter(x=[f"{v}%" for v in d["top_pct"]], y=d["top_pct"] / 100, mode="lines",
                                line=dict(color=GRAY, dash="dot"), name="בחירה אקראית")])
    fig.update_xaxes(title="אחוז הנשים בסיכון הגבוה ביותר שמקבלות מעקב")
    fig.update_yaxes(title="אחוז מהמקרים שנתפסים", tickformat=".0%", range=[0, 1.1])
    return _style(fig, 380, "אם נעקוב רק אחרי X% מהנשים, כמה מקרים נתפוס?")


def fig_final_roc(s5, name):
    fig = go.Figure()
    for p, nm, col in [(s5["p"], f"{name} (המומלץ)", BLUE), (s5["pb"], "בסיס: רגרסיה לוגיסטית על משתני האפיון", ORANGE)]:
        fpr, tpr, _ = roc_curve(s5["y"], p)
        idx = np.linspace(0, len(fpr) - 1, min(400, len(fpr))).astype(int)
        fig.add_trace(go.Scatter(x=fpr[idx], y=tpr[idx], name=nm, line=dict(color=col, width=2)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color=GRAY, dash="dot"), name="ניחוש"))
    fig.update_xaxes(title="False Positive Rate")
    fig.update_yaxes(title="Recall")
    return _style(fig, 420, "עקומת ROC על סט הבדיקה הסופי")


# ---------------------------------------------------------------------------
# הרצה לכל משתנה מטרה
# ---------------------------------------------------------------------------
def run_target(df, target, args):
    log(f"=== {TARGETS[target]['he']} ===")
    d = df[df[target].notna()]
    d = d.sample(n=min(args.sample, len(d)), random_state=SEED).reset_index(drop=True)
    for e, (_, _, fn, _) in ENGINEERED.items():
        d[e] = fn(d)
    y_all = d[target].astype(int).values
    dev, test = train_test_split(d.index, test_size=0.2, stratify=y_all, random_state=SEED)
    Xdev, ydev = d.loc[dev].reset_index(drop=True), y_all[dev]
    Xte, yte = d.loc[test].reset_index(drop=True), y_all[test]

    cands = [f for f in FIELDS if FIELDS[f]["timing"] == "early" and f in d.columns and d[f].notna().any()]
    sel_n = min(args.sel_n, len(Xdev))
    Xs, ys = Xdev.iloc[:sel_n], ydev[:sel_n]
    t0 = time.time()
    s1 = step1_selection(Xs, ys, cands, args.folds)
    s2 = step2_engineering(Xs, ys, s1["selected"], args.folds)
    tune_n = min(args.tune_n, len(Xdev))
    res, best_kind, simple_ok = step3_tuning(Xdev.iloc[:tune_n], ydev[:tune_n], s2["final"], args.folds, args.rf_trees)
    rec_kind = "lr" if simple_ok and best_kind != "lr" else best_kind
    est = res[rec_kind]["estimator"]
    s4 = step4_threshold(est, Xdev.iloc[:tune_n], ydev[:tune_n], s2["final"], args.folds)
    spec = [f for f in cfg.ACTIVE_FEATURES if f in cfg.FROM_SPEC and FIELDS[f]["timing"] == "early" and f in d.columns]
    s5 = step5_final(est, Xdev, ydev, Xte, yte, s2["final"], s4["rec"]["threshold"], spec)
    log(f"  סיום: AUC סופי {s5['auc']:.3f} ({time.time() - t0:.0f} שנ')")
    return dict(target=target, n=len(d), n_dev=len(Xdev), n_test=len(Xte), sel_n=sel_n, tune_n=tune_n,
                cands=cands, s1=s1, s2=s2, res=res, best_kind=best_kind, rec_kind=rec_kind, simple_ok=simple_ok,
                s4=s4, s5=s5, spec=spec, secs=time.time() - t0)


# ---------------------------------------------------------------------------
# הדו"ח
# ---------------------------------------------------------------------------
def pct(v):
    return f"{v:.0%}"


def auc_words(a):
    if a < 0.6:
        return "חלשה"
    if a < 0.7:
        return "בינונית, אופיינית לחיזוי מוקדם מנתוני תעודת לידה"
    if a < 0.8:
        return "טובה"
    return "גבוהה מאוד (כדאי לוודא שאין דליפת מידע)"


def section(r):
    t = r["target"]
    s1, s2, s4, s5, res = r["s1"], r["s2"], r["s4"], r["s5"], r["res"]
    rec = res[r["rec_kind"]]
    sel = s1["selected"]
    useless = [f for f in s1["drop"].query("drop <= 0.0005")["feature"]]
    top3 = [he(f) for f in s1["curve"]["feature"].iloc[:3]]
    eng_good = s2["keep"]
    eng_lr_only = [f for f in s2["table"].query("d_lr > 0.002 and d_hgb <= 0.001")["feature"]]
    rr = s4["rec"]
    d20 = s4["deciles"].query("top_pct == 20")["captured"].iloc[0]
    params = ", ".join(f"{k}={v}" for k, v in rec["best_params"].items())
    gain = s5["auc"] - s5["base_auc"]

    h = [f'<section id="{t}"><h2>🎯 {TARGETS[t]["he"]}</h2>']
    h.append(f"""<div class="summary"><h3>השורה התחתונה</h3><ul>
<li>המודל המומלץ הוא <b>{rec['name']}</b> עם <b>{len(s2['final'])} משתנים</b>.</li>
<li>על נשים שהמודל לא ראה אף פעם הוא הגיע ל-<b>AUC של {s5['auc']:.3f}</b> (טווח סביר: {s5['ci'][0]:.3f} עד {s5['ci'][1]:.3f}). זו יכולת הפרדה {auc_words(s5['auc'])}.</li>
<li>לעומת מודל הבסיס (רגרסיה לוגיסטית על כל משתני האפיון) זה שיפור של <b>{gain:+.3f}</b> ב-AUC{', עם פחות משתנים' if len(s2['final']) < len(r['spec']) else ''}.</li>
<li>שלושת המשתנים החזקים ביותר: <b>{', '.join(top3)}</b>.</li>
<li>במעקב אחרי 20% מהנשים בסיכון הגבוה ביותר נתפוס כ-<b>{pct(d20)}</b> מהמקרים, לעומת 20% בבחירה אקראית.</li>
</ul></div>""")

    h.append(f"""<h3>שלב 1: בחירת משתנים</h3>
<p>בדקנו {len(r['cands'])} משתנים שידועים בטרימסטר הראשון. כל המדידות כאן הן AUC ממוצע באימות צולב של {ARGS.folds} חלקים,
על מדגם של {r['sel_n']:,} לידות, עם מודל Gradient Boosting (מהיר ותופס קשרים מורכבים).</p>
<div class="box"><b>בנייה הדרגתית:</b> מתחילים מאפס משתנים. בכל סבב מנסים להוסיף כל אחד מהמשתנים שנשארו, ובוחרים את זה שהכי מעלה את ה-AUC.
הגרף מראה איפה הוספת משתנים מפסיקה לעזור. בחרנו את המספר הקטן ביותר שנמצא במרחק של עד 0.003 מהשיא, כי מודל פשוט יותר יציב יותר וקל יותר להסביר.</div>
{fig_curve(s1)}
<p><b>המסקנה:</b> {s1['k_rec']} משתנים נותנים כמעט את כל המידע (AUC של {s1['curve']['auc'].iloc[s1['k_rec'] - 1]:.3f}, לעומת {s1['full_auc']:.3f} עם כל {len(r['cands'])} המשתנים).
הנבחרים, לפי סדר הכניסה: {', '.join(he(f) for f in sel)}.</p>
<div class="box"><b>בדיקת הסרה:</b> מאמנים עם כל המשתנים, ואז מסירים כל פעם משתנה אחד. אם ה-AUC כמעט לא זז, המשתנה מיותר,
כי או שאין בו מידע או שמשתנה אחר כבר מספר את אותו סיפור (למשל גובה ומשקל כש-BMI קיים).</div>
{fig_drop(s1)}
<p><b>משתנים שאפשר לוותר עליהם</b> (ההסרה שלהם לא פוגעת): {', '.join(he(f) for f in useless) or 'אין'}.</p>""")

    h.append(f"""<h3>שלב 2: הנדסת משתנים</h3>
<p>יצרנו {len(s2['table'])} משתנים חדשים מהקיימים, והוספנו כל אחד בנפרד לסט הנבחר. בדקנו גם עם רגרסיה לוגיסטית, כי היא לא יודעת לבד לזהות
קשר בצורת U (כמו "גם צעירות מאוד וגם מבוגרות בסיכון"), ולכן משתנים כמו 'גיל קיצוני' עוזרים לה יותר מאשר למודלי עצים.
שינויים קטנים מ-0.001 הם בגדר רעש סטטיסטי. משתנה נכנס לסט הסופי רק אם שיפר ביותר מ-0.001 (עצים) או 0.002 (לוגיסטית).</p>
{fig_eng(s2)}
<table><tr><th>משתנה חדש</th><th>מה הוא אומר</th><th>שינוי AUC (עצים)</th><th>שינוי AUC (לוגיסטית)</th></tr>
{''.join(f"<tr><td>{ENGINEERED[x.feature][0]}</td><td>{ENGINEERED[x.feature][1]}</td><td>{x.d_hgb:+.4f}</td><td>{x.d_lr:+.4f}</td></tr>" for x in s2['table'].itertuples())}
</table>
<p><b>המסקנה:</b> {('נכנסו לסט הסופי: ' + ', '.join(ENGINEERED[f][0] for f in eng_good) + '.') if eng_good else 'אף משתנה חדש לא שיפר באופן משמעותי. זו תוצאה נפוצה עם מודלי עצים, שכבר מוצאים את השילובים לבד.'}
{(' משתנים שעזרו רק לרגרסיה הלוגיסטית: ' + ', '.join(ENGINEERED[f][0] for f in eng_lr_only) + '. זה בדיוק ההבדל בין מודל ליניארי למודל עצים.') if eng_lr_only else ''}
ה-AUC עם Gradient Boosting: {s2['base_hgb']:.3f} ← {s2['after_hgb']:.3f}. עם רגרסיה לוגיסטית: {s2['base_lr']:.3f} ← {s2['after_lr']:.3f}.</p>""")

    rows = "".join(
        f"<tr{' class=hl' if k == r['rec_kind'] else ''}><td>{v['name']}</td><td>{v['cv_auc']:.4f} ± {v['cv_sd']:.4f}</td>"
        f"<td dir=ltr>{', '.join(f'{a}={b}' for a, b in v['best_params'].items())}</td><td>{v['n_combos']}</td><td>{v['secs']:.0f}</td></tr>"
        for k, v in sorted(res.items(), key=lambda kv: -kv[1]["cv_auc"]))
    why = ("הרגרסיה הלוגיסטית קרובה מאוד למנצח (פחות מ-0.005), ולכן אנחנו ממליצים עליה: היא פשוטה, יציבה, וקל להסביר אותה לצוות רפואי בעזרת Odds Ratios."
           if r["rec_kind"] == "lr" and r["best_kind"] != "lr" else
           f"{rec['name']} השיג את ה-AUC הגבוה ביותר" + (", והפער מהרגרסיה הלוגיסטית מצדיק את המורכבות." if r["rec_kind"] != "lr" else "."))
    h.append(f"""<h3>שלב 3: כוונון מודלים</h3>
<p>לכל מודל בדקנו כמה שילובים של היפר-פרמטרים (Grid Search), וכל שילוב נבדק באימות צולב של {ARGS.folds} חלקים
על {r['tune_n']:,} לידות. ה-± הוא סטיית התקן בין החלקים: אם ההפרש בין שני מודלים קטן ממנה, ההבדל ביניהם כנראה מקרי.</p>
{fig_models(res)}
<table><tr><th>מודל</th><th>AUC</th><th>הפרמטרים הטובים</th><th>שילובים שנבדקו</th><th>שניות</th></tr>{rows}</table>
<p><b>המסקנה:</b> {why}</p>""")

    t4 = s4["table"]
    trs = "".join(f"<tr{' class=hl' if abs(x.recall - rr['recall']) < 1e-9 else ''}><td>{x.recall:.0%}</td><td>{x.precision:.1%}</td>"
                  f"<td>{x.flagged:.0%}</td><td>{x.nns:.1f}</td><td>{x.threshold:.3f}</td></tr>" for x in t4.itertuples())
    h.append(f"""<h3>שלב 4: בחירת סף</h3>
<p>המודל נותן לכל אישה הסתברות. כדי להחליט "בסיכון / לא בסיכון" צריך לבחור סף. אין סף "נכון": זו החלטה רפואית-כלכלית בין פספוסים
(נשים בסיכון שלא נקבל) לאזעקות שווא (מעקב מיותר). הנתונים כאן הם תחזיות מאימות צולב, כדי לא "לבזבז" את סט הבדיקה.</p>
{fig_threshold(s4)}
<table><tr><th>Recall (נתפסים)</th><th>Precision</th><th>% מהנשים שמסומנות</th><th>כמה צריך לסמן כדי לתפוס מקרה אחד</th><th>סף</th></tr>{trs}</table>
<p><b>ההמלצה:</b> סף של {rr['threshold']:.3f}. הוא תופס כ-{rr['recall']:.0%} מהמקרים ומסמן כ-{rr['flagged']:.0%} מהנשים.
בערך אחת מכל {rr['nns']:.0f} נשים שמסומנות באמת תלד {'מוקדם' if t == 'PRETERM' else 'תינוק במשקל נמוך'} (לעומת אחת מכל {1 / s5['prevalence']:.0f} באוכלוסייה).
אם המשאבים מוגבלים, בחרו שורה עם Recall נמוך יותר.</p>
{fig_deciles(s4)}""")

    cm = s5["cm"]
    h.append(f"""<h3>שלב 5: בדיקה סופית</h3>
<p>{r['n_test']:,} לידות (20%) הופרדו בהתחלה ולא השתתפו באף שלב. רק עכשיו, פעם אחת, אימנו את המודל המומלץ על כל {r['n_dev']:,} הלידות האחרות ובדקנו עליהן.
זה המספר שאפשר לדווח בפרויקט.</p>
{fig_final_roc(s5, rec['name'])}
<table><tr><th>מדד</th><th>המודל המומלץ</th><th>בסיס (לוגיסטית, משתני האפיון)</th></tr>
<tr><td>ROC-AUC</td><td>{s5['auc']:.3f} ({s5['ci'][0]:.3f}-{s5['ci'][1]:.3f})</td><td>{s5['base_auc']:.3f}</td></tr>
<tr><td>PR-AUC (בסיס אקראי: {s5['prevalence']:.3f})</td><td>{s5['pr_auc']:.3f}</td><td>{s5['base_pr']:.3f}</td></tr>
<tr><td>Recall בסף שנבחר</td><td>{s5['recall']:.1%}</td><td>-</td></tr>
<tr><td>Precision בסף שנבחר</td><td>{s5['precision']:.1%}</td><td>-</td></tr></table>
<p>מטריצת בלבול בסף שנבחר: זוהו נכון {cm['tp']:,}, פוספסו {cm['fn']:,}, אזעקות שווא {cm['fp']:,}, נכון שאין סיכון {cm['tn']:,}.</p>
<p class="small">הפרמטרים של המודל הסופי: <span dir="ltr">{params or 'ברירת מחדל'}</span>. משך הניתוח: {r['secs'] / 60:.1f} דקות.</p></section>""")
    return "\n".join(h)


def build_report(results, data_name, is_demo):
    css = """body{font-family:Arial,Helvetica,sans-serif;direction:ltr;margin:0;color:#191919;line-height:1.6}
.page{direction:rtl;max-width:1100px;margin:auto;padding:20px 28px}
h1{font-size:1.9rem}h2{border-bottom:3px solid #257de0;padding-bottom:6px;margin-top:48px}h3{margin-top:34px;color:#1a5fb0}
.summary{background:#eef5fd;border-right:5px solid #257de0;padding:8px 20px;border-radius:8px}
.box{background:#f6f7f9;border-right:4px solid #9c9c9c;padding:8px 14px;border-radius:6px;margin:10px 0}
.demo{background:#fdecec;border-right:5px solid #ec4647;padding:10px 16px;border-radius:8px;font-weight:bold}
table{border-collapse:collapse;width:100%;margin:12px 0;font-size:.92rem}th,td{border-bottom:1px solid #e5e5e5;padding:6px 8px;text-align:right}
th{background:#f6f7f9}tr.hl{background:#fff4e5;font-weight:bold}.small{color:#666;font-size:.85rem}
nav a{margin-left:16px}.js-plotly-plot{direction:ltr}"""
    when = time.strftime("%d/%m/%Y %H:%M")
    nav = " ".join(f'<a href="#{r["target"]}">{TARGETS[r["target"]]["he"]}</a>' for r in results)
    intro = f"""<h1>📑 דו"ח ניתוח אוטומטי: חיזוי מוקדם של סיבוכי לידה</h1>
<p class="small">נוצר ב-{when} מתוך {data_name}. {nav}</p>
{'<div class="demo">שימו לב: הדו"ח הזה נוצר על נתוני דמו סינתטיים. המספרים לא אמיתיים. הריצו שוב על הקובץ האמיתי.</div>' if is_demo else ''}
<div class="box"><b>מה עשינו:</b> הרצנו אוטומטית את 5 השלבים של בניית מודל: בחירת משתנים, הנדסת משתנים, כוונון מודלים, בחירת סף ובדיקה סופית.
השתמשנו <b>רק במשתנים שידועים בטרימסטר הראשון</b>, כדי שלא תהיה דליפת מידע. לצורך זמן ריצה סביר על מחשב נייד, עבדנו על מדגם אקראי
של {results[0]['n']:,} לידות לכל משתנה מטרה (חלק מהשלבים על תת-מדגם קטן יותר, כמצוין בכל שלב). מדגם בגודל הזה מספיק כדי שה-AUC יהיה יציב בטווח של כ-±0.01.</div>"""
    body = "\n".join(section(r) for r in results)
    return f"""<!DOCTYPE html><html lang="he"><head><meta charset="utf-8"><title>דו"ח ניתוח אוטומטי</title>
<script>{get_plotlyjs()}</script><style>{css}</style></head><body><div class="page" dir="rtl">{intro}{body}</div></body></html>"""


def to_json(results):
    out = []
    for r in results:
        out.append(dict(
            target=r["target"], n=r["n"], recommended_model=r["res"][r["rec_kind"]]["name"],
            recommended_params=r["res"][r["rec_kind"]]["best_params"], features=r["s2"]["final"],
            test_auc=r["s5"]["auc"], test_auc_ci=r["s5"]["ci"], test_pr_auc=r["s5"]["pr_auc"],
            baseline_auc=r["s5"]["base_auc"], threshold=r["s4"]["rec"]["threshold"],
            cv_auc={v["name"]: v["cv_auc"] for v in r["res"].values()},
            forward_curve=r["s1"]["curve"][["k", "feature", "auc"]].to_dict("records")))
    return out


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="קובץ Parquet (ברירת מחדל: הראשון שנמצא)")
    ap.add_argument("--targets", default="PRETERM,LBW")
    ap.add_argument("--sample", type=int, default=150_000, help="כמה לידות לכל משתנה מטרה")
    ap.add_argument("--sel-n", type=int, default=60_000, help="גודל המדגם לבחירת משתנים")
    ap.add_argument("--tune-n", type=int, default=60_000, help="גודל המדגם לכוונון")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--rf-trees", type=int, default=150)
    ap.add_argument("--singletons", action="store_true", help="רק לידות של עובר יחיד")
    ap.add_argument("--fast", action="store_true", help="גרסה מהירה לבדיקה")
    ap.add_argument("--out", default="auto_report.html")
    ARGS = ap.parse_args()
    if ARGS.fast:
        ARGS.sample, ARGS.sel_n, ARGS.tune_n, ARGS.rf_trees = 60_000, 20_000, 25_000, 80

    here = Path(__file__).parent
    path = Path(ARGS.data) if ARGS.data else next(
        (here / c for c in ["nataly2025.parquet", "natality2025.parquet", "nataly2025_sample.parquet", "demo_sample.parquet"]
         if (here / c).exists()), None)
    if path is None or not path.exists():
        raise SystemExit("לא נמצא קובץ נתונים. הריצו קודם prepare_data.py או תנו --data")
    log(f"טוען {path.name}")
    raw = pd.read_parquet(path)
    df = sch.clean(raw, singletons_only=ARGS.singletons)
    results = [run_target(df, t.strip(), ARGS) for t in ARGS.targets.split(",")]
    html = build_report(results, path.name, path.name.startswith("demo"))
    out = here / ARGS.out if not Path(ARGS.out).is_absolute() else Path(ARGS.out)
    out.write_text(html, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(to_json(results), ensure_ascii=False, indent=2, default=float),
                                        encoding="utf-8")
    log(f"הדו\"ח נשמר: {out}")


ARGS = None
if __name__ == "__main__":
    main()
