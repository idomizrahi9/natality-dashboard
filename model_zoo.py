"""
model_zoo.py
============
כל המודלים של הדשבורד במקום אחד: איך בונים כל מודל, אילו היפר-פרמטרים יש לו,
והסבר בעברית איך הוא "חושב". כדי להוסיף מודל חדש מוסיפים כאן רשומה ל-MODELS.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from natality_schema import FIELDS

import os

# בענן של Streamlit (הקוד נמצא תחת /mount/src) יש כ-1GB זיכרון, אז עובדים על ליבה אחת ובמודלים קטנים יותר
IS_CLOUD = os.path.exists("/mount/src")
N_JOBS = 1 if IS_CLOUD else -1


# ---------------------------------------------------------------------------
# עיבוד מקדים (Preprocessing)
# ---------------------------------------------------------------------------
def make_preprocessor(features: list[str]) -> ColumnTransformer:
    """
    * משתנים מספריים/סדורים/בינאריים: משלימים ערך חסר בחציון + מוסיפים עמודת 'היה חסר' + מנרמלים.
    * משתנים קטגוריאליים (מוצא, תשלום...): משלימים בערך השכיח ומפרקים לעמודות 0/1 (One-Hot).
    """
    cat = [f for f in features if FIELDS.get(f, {}).get("kind") == "cat"]
    num = [f for f in features if f not in cat]
    steps = []
    if num:
        steps.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), num))
    if cat:
        steps.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.002)),
        ]), cat))
    return ColumnTransformer(steps, verbose_feature_names_out=False)


# ---------------------------------------------------------------------------
# קטלוג המודלים
# כל פרמטר: (שם בעברית, סוג ווידג'ט, ערכים, ברירת מחדל, הסבר)
# ---------------------------------------------------------------------------
MODELS: dict[str, dict] = {
    "Dummy (מודל 'טיפש')": dict(
        build=lambda p, bal: DummyClassifier(strategy="prior"),
        params={},
        family="בסיס להשוואה",
        how="""המודל הזה בכלל לא מסתכל על המשתנים. הוא תמיד מנבא את השיעור הממוצע של לידה מוקדמת (כ-10%).
**למה צריך אותו?** הוא קו האפס. אם המודל ה'חכם' שלכם לא עוקף אותו בבירור, הוא לא למד כלום.
שימו לב: ה-Accuracy שלו יוצא כ-90%! זו בדיוק הסיבה ש-Accuracy מטעה בנתונים לא מאוזנים.""",
        pros="פשוט, מראה מהו 'הניחוש העיוור'.", cons="לא מזהה אף אישה בסיכון (Recall = 0).",
    ),
    "רגרסיה לוגיסטית": dict(
        build=lambda p, bal: LogisticRegression(C=p["C"], max_iter=2000,
                                                class_weight="balanced" if bal else None),
        params={"C": ("עוצמת רגולריזציה הפוכה (C)", "select", [0.01, 0.1, 1.0, 10.0], 1.0,
                      "C קטן = המודל 'מרוסן' יותר ומקדמים קטנים יותר (פחות Overfitting). C גדול = חופש רב יותר.")},
        family="מודל ליניארי (Baseline לפי האפיון)",
        how="""המודל נותן לכל משתנה **משקל** (מקדם). הוא מחבר: משקל × ערך לכל המשתנים, ומעביר את הסכום דרך פונקציית
סיגמואיד שהופכת אותו להסתברות בין 0 ל-1.
* מקדם חיובי = המשתנה מעלה את הסיכון, שלילי = מוריד.
* **e בחזקת המקדם = Odds Ratio**: פי כמה הסיכויים גדלים כשהמשתנה עולה ביחידה אחת (אחרי נרמול: בסטיית תקן אחת).
זה המודל הכי קל להסבר לרופאים, ולכן הוא ה-Baseline הקלאסי.""",
        pros="מהיר, יציב, קל לפרש (Odds Ratios).",
        cons="מניח קשר 'ישר' בין כל משתנה לסיכון. לא תופס לבד אינטראקציות או קשר בצורת U (כמו גיל צעיר מאוד וגם מבוגר).",
    ),
    "עץ החלטה": dict(
        build=lambda p, bal: DecisionTreeClassifier(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                                    class_weight="balanced" if bal else None, random_state=0),
        params={"max_depth": ("עומק מקסימלי", "slider", (1, 15), 4,
                              "כמה שאלות 'כן/לא' ברצף העץ מורשה לשאול. עמוק מדי = משנן את הנתונים (Overfitting)."),
                "min_samples_leaf": ("מינימום דגימות בעלה", "select", [1, 20, 100, 500, 2000], 100,
                                     "כמה נשים לפחות צריכות להיות בכל קבוצה סופית. ערך גבוה = עץ יציב יותר.")},
        family="מודל מבוסס עצים",
        how="""העץ שואל שאלות כן/לא, כל פעם את השאלה שהכי טוב **מפרידה** בין לידות מוקדמות לרגילות
(למשל: 'האם תאומים?' ואז 'האם הייתה לידה מוקדמת בעבר?'). בסוף כל מסלול יש 'עלה' עם שיעור הסיכון של הנשים שהגיעו אליו.
מדד ההפרדה נקרא **Gini impurity**: כמה הקבוצה 'מעורבבת'.""",
        pros="אפשר לצייר אותו ולהסביר כל החלטה. תופס אינטראקציות וקשרים לא ליניאריים.",
        cons="לא יציב: שינוי קטן בנתונים יכול לשנות את כל העץ. עץ עמוק עושה Overfitting מהר.",
    ),
    "Random Forest": dict(
        build=lambda p, bal: RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                                    min_samples_leaf=50, n_jobs=N_JOBS, random_state=0,
                                                    class_weight="balanced_subsample" if bal else None),
        params={"n_estimators": ("מספר עצים", "select", [50, 100, 200] if IS_CLOUD else [50, 100, 200, 400], 100,
                                 "כמה עצים מצביעים יחד. יותר עצים = יציב יותר, אבל איטי יותר."),
                "max_depth": ("עומק מקסימלי לכל עץ", "slider", (2, 15 if IS_CLOUD else 25), 10, "עומק כל עץ ביער.")},
        family="מודל מבוסס עצים (Ensemble: Bagging)",
        how="""בונים **הרבה עצים**, וכל אחד רואה מדגם אקראי אחר של הנשים ותת-קבוצה אקראית של המשתנים.
התחזית הסופית היא **ממוצע** של כל העצים. כל עץ לבד טועה, אבל הטעויות שלהם שונות ו'מתקזזות'.
זה נקרא Bagging, והרעיון: 'חוכמת ההמונים' של עצים.""",
        pros="חזק כמעט 'מהקופסה', עמיד ל-Overfitting, נותן חשיבות משתנים.",
        cons="קופסה שחורה יותר מעץ בודד. כבד בזיכרון ואיטי עם הרבה עצים.",
    ),
    "Gradient Boosting": dict(
        build=lambda p, bal: HistGradientBoostingClassifier(learning_rate=p["learning_rate"], max_iter=p["max_iter"],
                                                            max_depth=p["max_depth"], random_state=0,
                                                            class_weight="balanced" if bal else None),
        params={"learning_rate": ("קצב למידה", "select", [0.01, 0.05, 0.1, 0.3], 0.1,
                                  "כמה כל עץ חדש 'מתקן' את הקודמים. קטן = לומד לאט אבל זהיר יותר."),
                "max_iter": ("מספר סבבים (עצים)", "select", [50, 100, 200, 400], 200, "כמה עצים מתקנים נבנים ברצף."),
                "max_depth": ("עומק כל עץ", "select", [2, 3, 5, 8], 3, "בבוסטינג משתמשים בעצים רדודים.")},
        family="מודל מבוסס עצים (Ensemble: Boosting)",
        how="""גם כאן הרבה עצים, אבל **ברצף**: כל עץ חדש מתמקד בנשים שהעצים הקודמים טעו לגביהן הכי הרבה,
ומנסה לתקן את השגיאה (ה-'Gradient' הוא כיוון התיקון). זו אותה משפחה כמו XGBoost ו-LightGBM.
בדרך כלל המודל הכי חזק בנתונים טבלאיים כמו שלנו.""",
        pros="בדרך כלל הדיוק הגבוה ביותר בנתונים טבלאיים. מטפל בערכים חסרים לבד.",
        cons="הרבה היפר-פרמטרים, יכול לעשות Overfitting אם לא מכווננים. קשה להסביר בלי כלים כמו SHAP.",
    ),
    "K שכנים קרובים (KNN)": dict(
        build=lambda p, bal: KNeighborsClassifier(n_neighbors=p["n_neighbors"], n_jobs=N_JOBS),
        params={"n_neighbors": ("מספר שכנים (K)", "select", [5, 25, 51, 101, 201], 51,
                                "בכמה נשים דומות מסתכלים. K קטן = רגיש לרעש, K גדול = 'מחליק' יותר.")},
        family="מודל מבוסס מרחק",
        how="""כדי לחזות לאישה חדשה, מחפשים את K הנשים **הכי דומות לה** בנתוני האימון (לפי מרחק בין הערכים),
והסיכון שלה = אחוז הלידות המוקדמות אצל השכנות. לכן חשוב מאוד לנרמל את המשתנים (אחרת גיל 'ישקול' יותר מ-0/1).""",
        pros="אינטואיטיבי מאוד, בלי הנחות על צורת הקשר.",
        cons="איטי בחיזוי על מאגרים גדולים, סובל מ'קללת הממדים' כשיש הרבה משתנים. אין לו class_weight.",
        max_train=20_000,
    ),
    "Naive Bayes": dict(
        build=lambda p, bal: GaussianNB(),
        params={},
        family="מודל הסתברותי",
        how="""משתמש בחוק בייס: מחשב לכל משתנה בנפרד כמה הוא נפוץ אצל לידות מוקדמות לעומת רגילות, וכופל.
הוא 'נאיבי' כי מניח שכל המשתנים **בלתי תלויים** זה בזה (למשל שגובה ומשקל לא קשורים), וזה כמעט אף פעם לא נכון.""",
        pros="מהיר מאוד, עובד גם עם מעט נתונים.", cons="ההנחה הנאיבית פוגעת בדיוק ובכיול ההסתברויות.",
    ),
    "רשת נוירונים (MLP)": dict(
        build=lambda p, bal: MLPClassifier(hidden_layer_sizes=p["hidden"], alpha=p["alpha"], max_iter=60,
                                           early_stopping=True, random_state=0),
        params={"hidden": ("ארכיטקטורה (נוירונים בכל שכבה)", "select", [(16,), (32,), (64, 32), (128, 64)], (32,),
                           "כמה שכבות נסתרות ובכל אחת כמה נוירונים."),
                "alpha": ("רגולריזציה (alpha)", "select", [1e-4, 1e-3, 1e-2, 1e-1], 1e-3,
                          "עונש על משקלים גדולים, מקטין Overfitting.")},
        family="למידה עמוקה (בסיסית)",
        how="""שכבות של 'נוירונים': כל נוירון הוא בעצם רגרסיה לוגיסטית קטנה, והפלט של שכבה אחת נכנס לשכבה הבאה.
כך הרשת יכולה ללמוד קשרים מורכבים מאוד. האימון נעשה ב-Backpropagation: מחשבים שגיאה ומעדכנים את כל המשקלים צעד אחר צעד.""",
        pros="גמיש מאוד, הבסיס לכל ה-Deep Learning.",
        cons="בנתונים טבלאיים בדרך כלל לא עוקף Gradient Boosting, קשה לפרש, רגיש לכיוונון. אין class_weight.",
    ),
}


def build_pipeline(model_name: str, params: dict, features: list[str], balance: bool) -> Pipeline:
    model = MODELS[model_name]["build"](params, balance)
    return Pipeline([("prep", make_preprocessor(features)), ("model", model)])


def metrics_at(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "ROC-AUC": roc_auc_score(y_true, proba),
        "PR-AUC": average_precision_score(y_true, proba),
        "Recall (רגישות)": recall_score(y_true, pred, zero_division=0),
        "Precision (דיוק חיובי)": precision_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "Specificity (סגוליות)": tn / max(tn + fp, 1),
        "Balanced Accuracy": balanced_accuracy_score(y_true, pred),
        "Accuracy": accuracy_score(y_true, pred),
        "_cm": np.array([[tn, fp], [fn, tp]]),
    }


def feature_names_out(pipe: Pipeline) -> list[str]:
    try:
        return list(pipe.named_steps["prep"].get_feature_names_out())
    except Exception:  # noqa: BLE001
        return []


def pretty_feature(name: str) -> str:
    """ממיר שם עמודה אחרי One-Hot (כמו MRACEHISP_2.0) לשם קריא בעברית."""
    if name.startswith("missingindicator_"):
        base = name.replace("missingindicator_", "")
        return f"{FIELDS.get(base, {}).get('he', base)}: חסר"
    for col, f in FIELDS.items():
        if name == col:
            return f["he"]
        if name.startswith(col + "_"):
            code = name[len(col) + 1:]
            try:
                code = str(int(float(code)))
            except ValueError:
                pass
            lab = f.get("labels", {}).get(code, code)
            return f"{f['he']} = {lab}"
    return name


def coef_table(pipe: Pipeline) -> pd.DataFrame | None:
    model = pipe.named_steps["model"]
    if not hasattr(model, "coef_"):
        return None
    names = feature_names_out(pipe)
    coefs = model.coef_.ravel()
    df = pd.DataFrame({"משתנה": [pretty_feature(n) for n in names], "מקדם": coefs, "Odds Ratio": np.exp(coefs)})
    return df.reindex(df["מקדם"].abs().sort_values(ascending=False).index)
