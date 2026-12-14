<div dir="rtl" align="right">

# מדריך ודוח מחקרי מעמיק: אלגוריתם ה־<span dir="ltr">Linear SVM</span>, מתודולוגיית ה־<span dir="ltr">PR-AUC</span> ותוצאות שלב ב' על 96 מינים

**פרויקט תזה (<span dir="ltr">M.Sc.</span>):** זיהוי וסיווג קולות ציפורים באמצעות ייצוגי למידה עמוקה (<span dir="ltr">`BirdNET v2.4`</span> מול <span dir="ltr">`BirdNET v3.0`</span>)  
**מאת:** עמיר עמאר | **מנחה:** פרופ' יזהר לבנר | **אוניברסיטת חיפה — החוג למדעי המחשב**  
**מיקום במסמכי האסטרטגיה:** <span dir="ltr">`/home/amir/Thesis/working-strategy/svm-methodology-and-results/`</span>  
**קבצי מימוש בקוד:** <span dir="ltr">`src/models/linear_svm.py`</span> · <span dir="ltr">`src/models/sigmoid_calibrator.py`</span> · <span dir="ltr">`scripts/embeddings/run_svm_experiment.py`</span> · <span dir="ltr">`scripts/reporting/plot_svm_evaluation.py`</span>

---

## 1. תקציר מנהלים ותמונת־על על כלל 96 המינים (`576` מודלים ראש־בראש)

בשלב זה השלמנו את המעבר מחיפוש דמיון גיאומטרי מבוסס קריאות ייחוס בודדות ב**שלב א'** (**<span dir="ltr">Multi-Query Euclidean & Cosine Sigmoid</span>**) לסיווג דיסקרימינטיבי מפוקח ב**שלב ב'** (**<span dir="ltr">Supervised Linear SVM</span>**), הכולל נרמול $\ell_2$, כוונון הפרמטר $C$ בוולידציה צולבת מקובצת־הקלטות (<span dir="ltr">`Recording-Group CV`</span>), וכיול הסתברויות <span dir="ltr">Platt</span> מחוץ־לקפל (<span dir="ltr">`Out-of-Fold`</span>), בהתאם למתודולוגיה של **<span dir="ltr">Allen-Ankins et al. (2025, Case Study 3, Fig. 6B–C)</span>**.

כדי להבטיח השוואה מדעית הוגנת ב־100%, כלל **192 מודלי ה־<span dir="ltr">SVM</span>** (96 מינים כפול 2 גרסאות <span dir="ltr">BirdNET</span>) אומנו על `70%` נתוני האימון ונבחנו על **אותם מקטעי בדיקה (<span dir="ltr">`30% Test`</span>) בדיוק** של שלב א' — ללא דליפת הקלטות מקור וללא הכנסת קריאות הייחוס לסט האימון.

| שלב ופרוטוקול | גרסת <span dir="ltr">BirdNET</span> | מימד ($D$) | ממוצע <span dir="ltr">`Test PR-AUC`</span> | חציון <span dir="ltr">`Test PR-AUC`</span> | ממוצע <span dir="ltr">`F1@p80`</span> | חציון <span dir="ltr">`F1@p80`</span> | קריסות סף (<span dir="ltr">`F1 = 0`</span>) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **שלב א':** <span dir="ltr">Euclidean Sigmoid</span> | `v2.4` | `1,024` | `0.5874` | `0.6233` | `0.4146` | `0.4328` | `13 / 96` |
| **שלב א':** <span dir="ltr">Euclidean Sigmoid</span> | `v3.0` | `1,280` | `0.6400` | `0.6898` | `0.4049` | `0.4400` | `16 / 96` |
| **שלב א':** <span dir="ltr">Cosine Sigmoid</span> | `v2.4` | `1,024` | `0.6823` | `0.7548` | `0.5423` | `0.5820` | `4 / 96` |
| **שלב א':** <span dir="ltr">Cosine Sigmoid</span> | `v3.0` | `1,280` | `0.7830` | `0.8243` | `0.6737` | `0.7312` | `2 / 96` |
| **שלב ב':** <span dir="ltr">Linear SVM (`L2 + OOF Platt`)</span> | **`v2.4`** | **`1,024`** | **`0.9201`** | **`0.9494`** | **`0.8455`** | **`0.8921`** | **`1 / 96`*** |
| **שלב ב':** <span dir="ltr">Linear SVM (`L2 + OOF Platt`)</span> | **`v3.0`** | **`1,280`** | **`0.9245`** | **`0.9576`** | **`0.8518`** | **`0.8894`** | **`1 / 96`*** |

> **ממצא מרכזי:** מסווג ה־<span dir="ltr">`Linear SVM`</span> מנצח את <span dir="ltr">`Multi-Query Cosine Sigmoid`</span> ב־**`95/96` מינים בגרסה `v2.4`** (שיפור ממוצע של **`+23.8%`** במדד <span dir="ltr">`PR-AUC`</span>) וב־**`94/96` מינים בגרסה `v3.0`** (שיפור ממוצע של **`+14.2%`**). ללא מקרה הקצה של הקורמורן הגמדי (הקלטת אימון בודדת), ממוצע ה־<span dir="ltr">`PR-AUC`</span> על 95 המינים עומד על **`0.930`** בגרסה `v2.4` ועל **`0.934`** בגרסה `v3.0`.

![השוואת 96 המינים: Linear SVM מול Multi-Query Sigmoid](figures/svm_vs_sigmoid_96species_summary.png)

---

## 2. צלילה מתמטית וגיאומטרית עמוקה: מה עומד מאחורי אלגוריתם ה־<span dir="ltr">Linear SVM</span> שממומש בקוד?

![גיאומטריית Soft-Margin Squared-Hinge SVM וחישוב PR-AUC מדרגתי](figures/svm_geometry_and_prauc_concept.png)

### 2.1 האינטואיציה הפיזיקלית: סינון צירי רעש לעומת "חרוט עיוור"
וקטור הייצוג שמוציא <span dir="ltr">`BirdNET`</span> ($\mathbf{x} \in \mathbb{R}^{D}$, כאשר $D = 1{,}024$ או $D = 1{,}280$) מקודד בו־זמנית **גם את הציפור וגם את הסביבה**: רוח, זרימת מים, מרחק מהמיקרופון וציוצים של מינים שכנים.
* ב**שלב א'** (<span dir="ltr">`Cosine Sigmoid`</span>), הנוסחה $\cos(\mathbf{x}, \mathbf{q}) = \tilde{\mathbf{x}}^\top \tilde{\mathbf{q}}$ מעניקה **משקל זהה ($1$) לכל אחד מתוך `1,280` הצירים**. לכן ציפור אחרת שמוקלטת באותו בית גידול או באותו תחום תדרים נכנסת לתוך החרוט ויוצרת התראות שווא (<span dir="ltr">`FP`</span>).
* ב**שלב ב'** (<span dir="ltr">`Linear SVM`</span>), אנו מנרמלים כל וקטור לספירת היחידה $\tilde{\mathbf{x}} = \mathbf{x} / \lVert \mathbf{x} \rVert_2$ ולומדים **מישור־על מפריד**:

</div>

<div dir="ltr" align="left">

$$f(\mathbf{x}) = \mathbf{w}^\top \tilde{\mathbf{x}} + b = \sum_{j=1}^{D} w_j \tilde{x}_j + b$$

</div>

<div dir="rtl" align="right">

וקטור המשקולות $\mathbf{w} \in \mathbb{R}^{D}$ לומד אוטומטית אילו צירים להדגיש ואילו לדכא:
1. **משקל חיובי גדול ($w_j > 0$):** צירים שמייחדים אך ורק את מין המטרה.
2. **איפוס רעשי רקע ($w_j \approx 0$):** צירי רעש סביבתי שמופיעים גם בהקלטות חיוביות וגם בשליליות — המודל מכבה אותם אוטומטית.
3. **קנס שלילי חזק ($w_j < 0$):** צירים שמאפיינים **מינים מבלבלים** (*<span dir="ltr">Hard Negatives / Confounders</span>*) — המודל דוחף אותם אקטיבית לצד השלילי של המישור.

---

### 2.2 גיאומטריית השוליים (*<span dir="ltr">Maximum Margin</span>*): מדוע ממזערים את $\frac{1}{2}\lVert \mathbf{w} \rVert_2^2$?
התבוננו ב**פאנל <span dir="ltr">A</span>** בדיאגרמה למעלה:
1. **משוואת מישור ההחלטה (הקו השחור הרציף):** אוסף כל הנקודות שבהן הציון מתאפס הוא $\mathcal{H}_0 = \{\tilde{\mathbf{x}} : \mathbf{w}^\top \tilde{\mathbf{x}} + b = 0\}$. הווקטור $\mathbf{w}$ ניצב תמיד למישור $\mathcal{H}_0$ ומצביע לעבר המחלקה החיובית.
2. **המרחק האוקלידי המדויק מהמישור:** הטלה אורתוגונלית של נקודה $\tilde{\mathbf{x}}_i$ על וקטור היחידה $\mathbf{w} / \lVert \mathbf{w} \rVert_2$ מראה שהמרחק הגיאומטרי המסומן שלה ממישור ההחלטה הוא:

</div>

<div dir="ltr" align="left">

$$d_{\text{geom}}(\tilde{\mathbf{x}}_i, \mathcal{H}_0) = \frac{\mathbf{w}^\top \tilde{\mathbf{x}}_i + b}{\lVert \mathbf{w} \rVert_2} = \frac{f(\mathbf{x}_i)}{\lVert \mathbf{w} \rVert_2}$$

</div>

<div dir="rtl" align="right">

3. **חופש הסקאלה וקביעת גבולות השוליים בערכים $\pm 1$:** אם נכפיל את $(\mathbf{w}, b)$ בקבוע חיובי $\kappa > 0$, המישור $(\kappa\mathbf{w})^\top \tilde{\mathbf{x}} + \kappa b = 0$ לא יזוז כלל. כדי לבטל את חופש הסקאלה קובעים נרמול קנוני: גבול השוליים החיובי (הקו הירוק המקווקו) מוגדר על־ידי $\mathbf{w}^\top \tilde{\mathbf{x}} + b = +1$, וגבול השוליים השלילי (הקו האדום המקווקו) על־ידי $\mathbf{w}^\top \tilde{\mathbf{x}} + b = -1$.
4. **רוחב הכביש הנקי בין שני הגבולות:** המרחק האנכי בין שני גבולות השוליים הוא בדיוק:

</div>

<div dir="ltr" align="left">

$$\text{Margin Width} = \frac{(+1) - (-1)}{\lVert \mathbf{w} \rVert_2} = \frac{2}{\lVert \mathbf{w} \rVert_2}$$

</div>

<div dir="rtl" align="right">

**מסקנה יסודית:** כדי לבנות את "הכביש הרחב והבטוח ביותר" בין מין המטרה לבין שאר הציפורים (מקסימום הכללה לנתוני <span dir="ltr">Test</span> חדשים לפי עקרון תער אוקאם), עלינו **להקטין ככל האפשר את הנורמה** $\lVert \mathbf{w} \rVert_2$, ובצורה חלקה ונוחה לגזירה: **למזער את הביטוי** $\frac{1}{2}\lVert \mathbf{w} \rVert_2^2$.

---

### 2.3 שוליים רכים (*<span dir="ltr">Soft Margin</span>*), פונקציית ה־<span dir="ltr">`Squared-Hinge`</span>, ווקטורי התמך הפעילים
בהקלטות טבע אמיתיות עם כ־`35,000` מקטעים באימון, בלתי־אפשרי לדרוש הפרדה קשיחה ללא אף חדירה לתוך רצועת השוליים. לכן מגדירים לכל דוגמה $i$ (עם תיוג $\tilde{y}_i \in \{-1, +1\}$) **משתנה רפיון** (*<span dir="ltr">Slack Variable</span>*) $\xi_i \ge 0$, שמודד בכמה היא פלשה לתוך הרצועה הצהובה בפאנל <span dir="ltr">A</span>:

</div>

<div dir="ltr" align="left">

$$\xi_i = \max\bigl(0,\, 1 - \tilde{y}_i (\mathbf{w}^\top \tilde{\mathbf{x}}_i + b)\bigr)$$

</div>

<div dir="rtl" align="right">

* **דוגמה חיובית קלה** ($\tilde{y}_i = +1$, ציון $f(\mathbf{x}_i) = +1.8$): מתקיים $1 - 1.8 = -0.8 \le 0$ ולכן $\xi_i = 0$ (**אפס עונש**).
* **דוגמה שלילית קלה** ($\tilde{y}_i = -1$, ציון $f(\mathbf{x}_i) = -2.1$): מתקיים $1 - (-1)(-2.1) = -1.1 \le 0$ ולכן $\xi_i = 0$ (**אפס עונש**).
* **דוגמה שלילית מבלבלת** ($\tilde{y}_i = -1$, העיגול האדום המודגש בפאנל <span dir="ltr">A</span> שקיבל $f(\mathbf{x}_i) = +0.10$): מתקיים $\xi_i = 1.10 > 0$, והיא משלמת קנס ריבועי $C \cdot \xi_i^2$.

#### מה בדיוק ממזער הקוד שלנו (<span dir="ltr">`LinearSVC(dual=False)`</span>)?
במימוש שלנו בקובץ <span dir="ltr">`src/models/linear_svm.py`</span> (באמצעות <span dir="ltr">`LinearSVC`</span> עם <span dir="ltr">`loss='squared_hinge'`</span> ועם <span dir="ltr">`dual=False`</span>), אנו ממזערים את **הפסד הציר הריבועי** (<span dir="ltr">`L2-Regularized Squared-Hinge Loss`</span>):

</div>

<div dir="ltr" align="left">

$$\min_{\mathbf{w}, b} \; J(\mathbf{w}, b) = \frac{1}{2}\lVert \mathbf{w} \rVert_2^2 + C \sum_{i=1}^{N} \underbrace{\max\bigl(0,\, 1 - \tilde{y}_i (\mathbf{w}^\top \tilde{\mathbf{x}}_i + b)\bigr)^2}_{\xi_i^2}$$

</div>

<div dir="rtl" align="right">

לפונקציה $J(\mathbf{w}, b)$ יש **שלוש תכונות מתמטיות מרכזיות**:
1. **גזירה ברציפות ($C^1$) בכל נקודה במרחב:** הנגזרת של $\max(0, u)^2$ היא $2\max(0, u)$, שהיא רציפה בנקודה $u = 0$ ומאפשרת אופטימיזציה מהירה מסדר שני (<span dir="ltr">`TRON Newton-CG`</span> או <span dir="ltr">`L-BFGS`</span>).
2. **קמירות חזקה (*<span dir="ltr">Strong Convexity</span>*):** בזכות האיבר $\frac{1}{2}\lVert \mathbf{w} \rVert_2^2$, מטריצת ההסיאן המוכללת מקיימת $\nabla^2 J \succeq I_D$. המשמעות: **קיים מינימום גלובלי יחיד ומוחלט**, וכל פותר מתכנס לאותו מישור בדיוק.
3. **דלילות וקטורי התמך (*<span dir="ltr">Support Vector Sparsity</span>*):** נסמן באמצעות $\mathcal{A}(\mathbf{w}, b) = \{i : \tilde{y}_i f(\mathbf{x}_i) < 1\}$ את קבוצת הדוגמאות הפעילות שבתוך רצועת השוליים. בנקודת המינימום הגלובלי $\nabla_{\mathbf{w}} J(\mathbf{w}^*, b^*) = \mathbf{0}$ מתקיים:

</div>

<div dir="ltr" align="left">

$$\mathbf{w}^* = \sum_{i \in \mathcal{A}} \alpha_i \, \tilde{y}_i \, \tilde{\mathbf{x}}_i, \qquad \alpha_i = 2C\bigl(1 - \tilde{y}_i f(\mathbf{x}_i)\bigr) > 0$$

</div>

<div dir="rtl" align="right">

> **תובנה קריטית:** מתוך כ־`35,000` מקטעי אימון, מעל `34,300` מקטעי רקע קלים נמצאים מחוץ לשוליים ($f(\mathbf{x}_i) \le -1$) ולכן מקבלים משקל $\boldsymbol{\alpha_i = 0}$ **מוחלט**! המישור $\mathbf{w}^*$ נבנה **אך ורק מכמה מאות וקטורי התמך הקשים שעל הגבול** — ולכן אי־האיזון הקיצוני (`1:140`) אינו מציף את ה־<span dir="ltr">SVM</span>.

---

### 2.4 מדוע פותרים במישור הפרימאלי (<span dir="ltr">`dual=False`</span>) ולא בדואלי?
בקוד שלנו (<span dir="ltr">`src/models/linear_svm.py`</span>, שורה 258) הגדרנו:

</div>

<div dir="ltr" align="left">

```python
use_dual = bool(n_samples <= n_features)
```

</div>

<div dir="rtl" align="right">

* אצלנו באימון יש $N \approx 35{,}000$ **מקטעים** ורק $D = 1{,}024$ או $D = 1{,}280$ **תכונות** ($N \gg D$).
* בבעיה **הדואלית** היינו נדרשים לפתור עבור `35,000` משתנים ומטריצת גרם בגודל $35{,}000 \times 35{,}000$ (כ־<span dir="ltr">`9.8 GB`</span> זיכרון).
* בבעיה **הפרימאלית** (<span dir="ltr">`dual=False`</span>) יש בסך הכול $D + 1 = 1{,}281$ **נעלמים** ($\mathbf{w} \in \mathbb{R}^{1280}$ יחד עם החותך $b \in \mathbb{R}$), ולכן אלגוריתם <span dir="ltr">`TRON`</span> או <span dir="ltr">`L-BFGS`</span> פותר אותה בשברירי שנייה ובדיוק מרבי.

---

### 2.5 בחירת $C^*$ וכיול הסתברויות <span dir="ltr">Platt</span> מחוץ־לקפל (<span dir="ltr">`5-Fold OOF + BFGS`</span>)
1. **תפקיד הפרמטר $C \in \{0.01, 0.1, 1.0, 10.0\}$:** מאזן בין רוחב הכביש ($\frac{1}{2}\lVert \mathbf{w} \rVert_2^2$) לבין הקנס על פלישה לשוליים ($C \sum \xi_i^2$). ערך $C$ קטן (`0.01`) מתאים לשירה סטריאוטיפית נקייה (כמו גדרון), ואילו $C \in \{1.0, 10.0\}$ מתאים למינים מגוונים עם שכנים אקוסטיים קרובים.
2. **פרוטוקול הכיול הנקי מדליפה:**
   * מחלקים את `70%` האימון ל־**5 קפלים מרובדים לפי הקלטת מקור** (<span dir="ltr">`Stratified Recording-Group 5-Fold CV`</span> לפי <span dir="ltr">`species::recording_id`</span>).
   * לכל ערך $C$ אוספים ציונים מחוץ־לקפל $f_{\text{oof}}(\mathbf{x}_i)$ ובוחרים את הערך $C^*$ שממקסם את <span dir="ltr">`OOF PR-AUC`</span>.
   * על ציוני $f_{\text{oof}}$ מאמנים באמצעות **<span dir="ltr">`BFGS`</span>** את סיגמואיד הכיול של **<span dir="ltr">Platt (1999)</span>** עם מטרות מוחלקות $t_+ = \frac{N_+ + 1}{N_+ + 2}$ לחיוביים ועם $t_- = \frac{1}{N_- + 2}$ לשליליים:

</div>

<div dir="ltr" align="left">

$$P(y = 1 \mid \mathbf{x}) = \frac{1}{1 + \exp\bigl(-(\beta_0 + \beta_1 f(\mathbf{x}))\bigr)} \quad \Longrightarrow \quad f^* = \frac{\ln\left(\frac{p^*}{1 - p^*}\right) - \beta_0}{\beta_1}$$

</div>

<div dir="rtl" align="right">

   * לבסוף מאמנים מישור־על סופי יחיד $(\mathbf{w}_{\text{final}}, b_{\text{final}})$ תחת $C^*$ על **100% מסט האימון**. מאחר שהציון מקיים $f(\mathbf{x}) \in (-\infty, +\infty)$, כל סף $p^* \in \{0.50, 0.80, 0.95\}$ בר־השגה (<span dir="ltr">`100% Reachable`</span>) בכל 96 המינים.

---

## 3. מה זה <span dir="ltr">`PR-AUC`</span> (<span dir="ltr">`Average Precision`</span>) לעומק — ואיך בדיוק אנו מחשבים אותו?

### 3.1 מדוע מדד ה־<span dir="ltr">`ROC-AUC`</span> מטעה במאגר שלנו (`1:140`)?
בסט הבדיקה של הבולבול צהוב־שת יש $N_+ = 106$ מקטעים חיוביים ומולם $N_- = 14{,}968$ מקטעים שליליים. נניח שמסווג מזהה `90` בולבולים (<span dir="ltr">`TP = 90`</span>, כלומר <span dir="ltr">`Recall = 84.9%`</span>), אך מסווג בטעות **`300` מקטעים של ציפורים אחרות כבולבול** (<span dir="ltr">`FP = 300`</span>, מול <span dir="ltr">`TN = 14,668`</span>):
* **מה מציגה עקומת ה־<span dir="ltr">`ROC`</span>?** שיעור התראות השווא הוא $\text{FPR} = \frac{300}{14{,}968} = 2.0\%$ בלבד, ולכן המודל מקבל **<span dir="ltr">`ROC-AUC ≈ 0.99`</span>** — אשליה של מודל מושלם משום ש־`14,668` השליליים הקלים מנפחים את המכנה.
* **מה מציגה עקומת ה־<span dir="ltr">`Precision-Recall`</span> (ומה חווה החוקר בשטח)?** מתוך `390` התראות, רק `90` נכונות:

</div>

<div dir="ltr" align="left">

$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}} = \frac{90}{90 + 300} = 23.1\%$$

</div>

<div dir="rtl" align="right">

  מעל **76% מההתראות שגויות!** במכנה של <span dir="ltr">`Precision`</span> **אין כלל <span dir="ltr">`TN`</span>**, ולכן <span dir="ltr">`PR-AUC`</span> הוא המדד המחמיר והתקני בספרות הביו־אקוסטית המודרנית (*<span dir="ltr">BirdSet, ICLR 2025</span>*; *<span dir="ltr">Allen-Ankins et al., 2025 Fig. 6C</span>*).

---

### 3.2 החישוב המדויק שורה־אחר־שורה בקוד (<span dir="ltr">`compute_pr_curve_and_ap`</span>)
בקובץ <span dir="ltr">`src/models/sigmoid_calibrator.py`</span> (שורות `40–66`), החישוב מבוצע בארבעה שלבים וקטוריים:

1. **שלב 1 — מיון כל מקטעי ה־<span dir="ltr">Test</span> מהציון הגבוה לנמוך:**

</div>

<div dir="ltr" align="left">

```python
order = np.argsort(-s if higher_is_better else s, kind="mergesort")
s_sorted = s[order]
y_sorted = y[order]
```

</div>

<div dir="rtl" align="right">

2. **שלב 2 — איחוד ציוני תיקו (<span dir="ltr">`Tied Scores`</span>) למניעת תלות בסדר השורות:**

</div>

<div dir="ltr" align="left">

```python
distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
threshold_idxs = np.r_[distinct_idx, len(y_sorted) - 1]
```

</div>

<div dir="rtl" align="right">

3. **שלב 3 — חישוב וקטורי של <span dir="ltr">`TP`</span>, <span dir="ltr">`FP`</span>, <span dir="ltr">`Precision`</span> ו־<span dir="ltr">`Recall`</span> לכל סף אפשרי:**

</div>

<div dir="ltr" align="left">

```python
tps = np.cumsum(y_sorted)[threshold_idxs].astype(np.float64)
fps = (1 + threshold_idxs - tps).astype(np.float64)
precision = tps / np.maximum(tps + fps, 1.0)
recall = tps / n_pos
```

</div>

<div dir="rtl" align="right">

4. **שלב 4 — אינטגרציית רימן מדרגתית ימנית מדויקת (ללא טרפז לינארי מוטה; <span dir="ltr">Davis & Goadrich, ICML 2006</span>):**

</div>

<div dir="ltr" align="left">

```python
prec_curve = np.r_[1.0, precision]
rec_curve  = np.r_[0.0, recall]
ap = float(np.sum((rec_curve[1:] - rec_curve[:-1]) * prec_curve[1:]))
```

$$\text{PR-AUC} \equiv \text{AP} = \sum_{k=1}^{M} (R_k - R_{k-1}) \cdot P_k$$

</div>

<div dir="rtl" align="right">

---

### 3.3 דוגמה מספרית פתורה ביד (המספרים המדויקים מפאנל <span dir="ltr">B</span> בדיאגרמה)
נניח שבסט הבדיקה יש $N = 100$ קליפים, מתוכם $N_+ = 4$ קריאות אמת ומולן $N_- = 96$ רעשי רקע (קו בסיס אקראי $4/100 = 0.040$). נניח ש־8 הקליפים בעלי הציון הגבוה ביותר מדורגים בסדר **`[1, 1, 0, 1, 0, 0, 0, 1]`**:

| מיקום ברשימה ($k$) | תיוג אמת ($y_k$) | <span dir="ltr">`TP`</span> מצטבר | <span dir="ltr">`FP`</span> מצטבר | <span dir="ltr">`Recall`</span> ($R_k$) | <span dir="ltr">`Precision`</span> ($P_k$) | רוחב מלבן ($\Delta R_k$) | תרומה לשטח ($\Delta R_k \cdot P_k$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| נקודת עוגן ($k = 0$) | — | `0` | `0` | `0.00` | `1.000` | — | — |
| **פגיעה #1** ($k = 1$) | **`1`** (ציפור) | `1` | `0` | **`0.25`** | **`1/1 = 1.000`** | **`0.25`** | **`0.2500`** |
| **פגיעה #2** ($k = 2$) | **`1`** (ציפור) | `2` | `0` | **`0.50`** | **`2/2 = 1.000`** | **`0.25`** | **`0.2500`** |
| טעות שווא ($k = 3$) | `0` (רעש) | `2` | `1` | `0.50` | `2/3 = 0.667` | `0.00` | `0.0000` |
| **פגיעה #3** ($k = 4$) | **`1`** (ציפור) | `3` | `1` | **`0.75`** | **`3/4 = 0.750`** | **`0.25`** | **`0.1875`** |
| 3 טעויות שווא ($k = 5..7$) | `0` (רעש) | `3` | `2..4` | `0.75` | יורד אל `3/7 = 0.429` | `0.00` | `0.0000` |
| **פגיעה #4** ($k = 8$) | **`1`** (ציפור) | `4` | `4` | **`1.00`** | **`4/8 = 0.500`** | **`0.25`** | **`0.1250`** |
| שאר הרקע ($k = 9..100$) | `0` (92 רעשים) | `4` | `5..96` | `1.00` | יורד עד `0.040` | `0.00` | `0.0000` |

סכום ארבעת המלבנים המוצללים בפאנל <span dir="ltr">B</span> נותן:

</div>

<div dir="ltr" align="left">

$$\text{PR-AUC (AP)} = 0.2500 + 0.2500 + 0.1875 + 0.1250 = \frac{1.00 + 1.00 + 0.75 + 0.50}{4} = \mathbf{0.8125}$$

</div>

<div dir="rtl" align="right">

---

## 4. ניתוח מפורט של שלושת הגרפים על מין בוחן: בולבול צהוב־שת (*<span dir="ltr">White-spectacled Bulbul</span>*)

בולבול צהוב־שת (`7` קריאות ייחוס מוחזקות בצד, `244` מקטעים חיוביים מתוך `15` הקלטות באימון, ו־`106` חיוביים מול `14,968` שליליים בסט הבדיקה) מדגים בחדות את כוחו של ה־<span dir="ltr">SVM</span>: במודל <span dir="ltr">`BirdNET v2.4`</span> הביצועים קופצים מ־`0.228` (אוקלידי) ומ־`0.566` (קוסינוס) אל **`0.942`**, ובמודל <span dir="ltr">`BirdNET v3.0`</span> אל **`0.949`** (ציון <span dir="ltr">`F1 = 0.899`</span> בסף <span dir="ltr">`p* = 0.95`</span>).

### גרף 1: היסטוגרמת המרווחים $f(\mathbf{x})$ וכיול ההסתברות של <span dir="ltr">Platt</span>
![בולבול צהוב-שת — גרף 1: היסטוגרמת מרווחי SVM וכיול Platt](figures/bulbul_svm_l2_fig1.png)

* **שורה עליונה:** התפלגות המרווחים $f(\mathbf{x}) = \mathbf{w}^\top \tilde{\mathbf{x}} + b$ על סט ה־<span dir="ltr">Test</span> בסקאלת <span dir="ltr">`symlog`</span>. האפור משמאל (<span dir="ltr">`TN`</span>) הוא הר השליליים (`14,954` מקטעים בגרסה `v3.0`), והירוק מימין (<span dir="ltr">`TP`</span>) הוא מקטעי הבולבול שנתפסו (`95` מתוך `106` בסף <span dir="ltr">`p* = 0.80`</span>, עם `14` התראות שווא בלבד).
* **שורה תחתונה:** הסיגמואיד השחור שנלמד מ־<span dir="ltr">`5-Fold OOF`</span> בלבד מול המעוינים הכתומים שמייצגים את שיעור הבולבולים האמיתי בסט ה־<span dir="ltr">Test</span> בכל תא מרווח.

### גרף 2: עקומות <span dir="ltr">Precision–Recall</span> (שחזור <span dir="ltr">Fig. 6C</span>) וסריקת הספים
![בולבול צהוב-שת — גרף 2: עקומת PR מול שלב הסיגמואיד וסריקת ספים](figures/bulbul_svm_l2_fig2.png)

* **פאנל שמאלי:** השוואה ישירה על אותם מקטעי <span dir="ltr">Test</span> בין <span dir="ltr">`Linear SVM`</span> (קווים רציפים) לבין <span dir="ltr">`Multi-Query Cosine Sigmoid`</span> (קווים מקווקוים).
* **פאנלים אמצעי וימני:** עקומות <span dir="ltr">`Precision`</span> (כחול), <span dir="ltr">`Recall`</span> (ירוק) ו־<span dir="ltr">`F1`</span> (סגול) לאורך סף המרווח $f^*$, המוכיחות שהספים המכוילים (<span dir="ltr">`p* = 0.80`</span> ו־<span dir="ltr">`p* = 0.95`</span>) פוגעים בפסגת ה־<span dir="ltr">`F1`</span> האופטימלית.

### גרף 3: הפרדת הביטחון (שחזור <span dir="ltr">Fig. 6B</span>) וזיהוי המינים המבלבלים
![בולבול צהוב-שת — גרף 3: התפלגות Model Confidence ומינים שכנים מבלבלים](figures/bulbul_svm_l2_fig3.png)

* **שורה עליונה:** גרפי כינור של <span dir="ltr">`Model confidence`</span> עבור **200 השליליים הקשים ביותר במאגר** מול כל `106` מקטעי הבולבול בסט ה־<span dir="ltr">Test</span>.
* **שורה תחתונה:** מיפוי המינים השכנים שמתקרבים ביותר למישור ההפרדה של הבולבול (קנית אפריקאית, עפרוני מצויץ, עלווית חורף, פשוש וצופית בוהקת) והדיפת רובם המוחלט אל מתחת לסף (<span dir="ltr">`Close TN`</span> באפור).

---

## 5. שבע תובנות עומק וכללים מתודולוגיים שחשוב לדעת לתזה

1. **חוק המעבר האמפירי מתוך הקורמורן הגמדי (הקלטה בודדת מול `3+` הקלטות):** המין היחיד מתוך 96 שבו ה־<span dir="ltr">SVM</span> נכשל (<span dir="ltr">`Pygmy Cormorant`</span>, ציון <span dir="ltr">`AP = 0.005`</span> לעומת `0.959` בקוסינוס סיגמואיד) נותר באימון עם **הקלטת מקור חיובית אחת בלבד** (<span dir="ltr">`train_pos_recordings = 1`</span>, בסך הכול `7` מקטעים), ולכן ביצע למידת קיצור־דרך (*<span dir="ltr">Shortcut Learning</span>*) על רעש הרקע שלה. **הכלל לתזה:** כאשר יש `1–2` הקלטות משתמשים בשיטת <span dir="ltr">`Multi-Query Cosine Sigmoid`</span> (או מצרפים את הקלטות הייחוס לאימון); החל מ־`3+` הקלטות (`95/96` מהמינים), מסווג ה־<span dir="ltr">`Linear SVM`</span> מנצח בנוק־אאוט (ממוצע **`0.934`** על 95 המינים).
2. **סגירת הפער בין <span dir="ltr">`BirdNET v2.4`</span> לבין <span dir="ltr">`BirdNET v3.0`</span>:** תחת <span dir="ltr">`Linear SVM`</span>, מודל `v2.4` מזנק ל־`0.9201` וכמעט משתווה למודל `v3.0` (`0.9245`) — הוכחה שהמידע האקוסטי כבר קיים בייצוג של `v2.4` וה־<span dir="ltr">SVM</span> מסנן את צירי הרעש שלו.
3. **התאמת $C$ למורכבות הקולית:** הערך <span dir="ltr">`C = 0.01`</span> נבחר למינים בעלי שירה קבועה ונקייה (כמו גדרון), בעוד <span dir="ltr">`C = 1.0`</span> או `10.0` נבחר למינים בעלי גיוון קולי גבוה ומבלבלים קרובים.
4. **תיקון היסט בייסיאני (<span dir="ltr">`Prior-Shift Offset`</span>) להקלטות השדה באגמון החולה:** במעבר משכיחות אימון (`1:140`) להקלטות שדה רציפות (`1:10,000`), מעדכנים אנליטית את החותך $\beta_0$ של <span dir="ltr">Platt</span> בהפרש הלוג־סיכויים ללא אימון מחדש (*<span dir="ltr">Sajja et al., Sep 2026</span>*).
5. **בחירת סף $p^*$ לפי המשימה האקולוגית:** לחיפוש מינים נדירים בהקלטות שדה ולילה (יעד $\text{Recall} \ge 0.90$) מומלץ לעבוד עם $p^* = 0.50$; לניטור אוטומטי נקי מהתראות שווא מומלץ לעבוד עם $p^* = 0.80$ או $p^* = 0.95$.
6. **יעילות חישובית בזיכרון (<span dir="ltr">`Dense BLAS L-BFGS`</span> מול <span dir="ltr">`Sparse LIBLINEAR`</span>):** פתרון ישיר של פונקציית ה־<span dir="ltr">`Squared-Hinge`</span> על מטריצות `float32` צפופות ב־<span dir="ltr">BLAS</span> חוסך כ־`70%` זיכרון לעומת הייצוג הדליל של <span dir="ltr">`LIBLINEAR`</span>, תוך זהות מספרית של 5 ספרות אחרי הנקודה.
7. **הצעד הבא להבסת <span dir="ltr">BirdNET</span> גם ב־10 המינים הרב־קוליים:** תיקון אניזוטרופיה (<span dir="ltr">`PCA Whitening`</span>), ריבוי אבות־טיפוס (<span dir="ltr">`Multi-Prototype / RBF Probing`</span>), והיתוך ייצוגים (<span dir="ltr">`BirdNET v3.0 ⊕ Perch 2.0 ⊕ Bird-MAE`</span>).

</div>
