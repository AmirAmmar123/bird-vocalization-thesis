<div dir="rtl" align="right">

# דוח התקדמות א' למנחה: אימון מסווגי <span dir="ltr">Linear SVM</span> וכיול הסתברויות <span dir="ltr">Platt</span> על ייצוגי <span dir="ltr">BirdNET</span> (`96` מינים)

**תאריך:** 16 בדצמבר 2026 | **מוגש אל:** פרופ' יזהר לבנר | **מאת:** עמיר עמאר (אוניברסיטת חיפה — החוג למדעי המחשב)  
**מאגר הניסוי:** <span dir="ltr">`Birds Israel filtered training set`</span> (`50,251` מקטעים, `96` מיני ציפורים, השוואת <span dir="ltr">`BirdNET v2.4`</span> מול <span dir="ltr">`BirdNET v3.0`</span>)  
**קובץ ה־PDF המלא להדפסה:** [Report_01_SVM_Training_and_BirdsIsrael_Benchmark_HE.pdf](file:///home/amir/Thesis/bird-vocalization-thesis/working-strategy/supervisor-reports-2026-12-16/Report_01_SVM_Training_and_BirdsIsrael_Benchmark_HE.pdf)

---

## 1. הרקע והשאלה המחקרית: למה עברנו מחיפוש מרחק ל־<span dir="ltr">Linear SVM</span>?

בשלב הראשון של המחקר בדקנו גישה פשוטה ואינטואיטיבית (בהשראת <span dir="ltr">Allen-Ankins et al., 2025</span>): לקחנו לכל מין `3–5` קריאות ייחוס נקיות (<span dir="ltr">*Reference Calls*</span>), מדדנו את המרחק האוקלידי או את דמיון הקוסינוס בינן לבין כל מקטע שמע במאגר, וכיילנו עקומת סיגמואיד שמתרגמת את הדמיון להסתברות.

כשבחנו איפה הגישה הזו מתקשה, ראינו בעיה פיזיקלית ברורה: וקטור הייצוג (<span dir="ltr">*Embedding*</span>) שמוציא <span dir="ltr">`BirdNET`</span> — בגודל `1,024` ממדים בגרסה `v2.4` ובגודל `1,280` ממדים בגרסה `v3.0` — אינו מקודד רק את הציפור עצמה. חלק מהצירים שלו מקודדים את תנאי הסביבה וההקלטה: רוח, מים, מרחק מהמיקרופון וציוצים של מינים שכנים מאותו בית גידול. דמיון קוסינוס רגיל נותן **משקל זהה לכל `1,280` הצירים**, ולכן בונה סביב קריאת הייחוס "חרוט עיוור־רקע" שמכניס פנימה גם מינים שכנים ומייצר התראות שווא.

כפי שסיכמנו בפגישה (לפי עקרון תער אוקאם ובהתאם ל־<span dir="ltr">Case Study 3, Fig. 6B–C</span> במאמר האוסטרלי), בדקנו בשלב זה האם **מסווג לינארי פשוט (<span dir="ltr">`Linear SVM`</span>)** שלומד מישור הפרדה אחד מול רעשי הרקע ושאר המינים מצליח לסנן את צירי הרעש האלו — מבלי להסתבך ברשת עמוקה שעלולה לשנן הקלטות ספציפיות.

| שיטת הסיווג | גרסת <span dir="ltr">BirdNET</span> | מימד ($D$) | ממוצע <span dir="ltr">`Test PR-AUC`</span> | חציון <span dir="ltr">`Test PR-AUC`</span> | חציון <span dir="ltr">`F1@p80`</span> | מינים עם <span dir="ltr">`F1 = 0`</span> |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **שלב א':** <span dir="ltr">Multi-Query Euclidean Sigmoid</span> | `v2.4` | `1,024` | `0.5874` | `0.6233` | `0.4328` | `13 / 96` |
| **שלב א':** <span dir="ltr">Multi-Query Euclidean Sigmoid</span> | `v3.0` | `1,280` | `0.6400` | `0.6898` | `0.4400` | `16 / 96` |
| **שלב א':** <span dir="ltr">Multi-Query Cosine Sigmoid</span> | `v2.4` | `1,024` | `0.6823` | `0.7548` | `0.5820` | `4 / 96` |
| **שלב א':** <span dir="ltr">Multi-Query Cosine Sigmoid</span> | `v3.0` | `1,280` | `0.7830` | `0.8243` | `0.7312` | `2 / 96` |
| **שלב ב':** <span dir="ltr">Linear SVM (`L2 + OOF Platt`)</span> | **`v2.4`** | **`1,024`** | **`0.9201`** | **`0.9494`** | **`0.8921`** | **`1 / 96`** |
| **שלב ב':** <span dir="ltr">Linear SVM (`L2 + OOF Platt`)</span> | **`v3.0`** | **`1,280`** | **`0.9245`** | **`0.9576`** | **`0.8894`** | **`1 / 96`** |

> **השורה התחתונה על `96` המינים:** כל המודלים נבחנו על **אותם מקטעי בדיקה (<span dir="ltr">`30% Test`</span>) בדיוק**. מסווג ה־<span dir="ltr">`Linear SVM`</span> מנצח את דמיון הקוסינוס ב־**`95` מתוך `96` מינים בגרסה `v2.4`** (זינוק של **`+23.8%`** בממוצע <span dir="ltr">`PR-AUC`</span>) וב־**`94` מתוך `96` מינים בגרסה `v3.0`** (זינוק של **`+14.2%`**). ללא מין קצה יחיד שנותר עם הקלטת אימון בודדת, הממוצע על `95` המינים מגיע ל־**`0.930`** בגרסה `v2.4` ול־**`0.934`** בגרסה `v3.0`.

![סיכום השוואת 96 המינים: Linear SVM מול Multi-Query Sigmoid](figures/svm_vs_sigmoid_96species_summary.png)

---

## 2. המתמטיקה והגיאומטריה: איך בדיוק בנינו ואימנו את ה־<span dir="ltr">Linear SVM</span>?

![גיאומטריית השוליים של ה-SVM וחישוב PR-AUC מדרגתי](figures/svm_geometry_and_prauc_concept.png)

### 2.1 נרמול לספירת היחידה ($\ell_2$) ומישור־העל המפריד
כדי שעוצמת ההקלטה (<span dir="ltr">Gain / SNR</span>) לא תשפיע על המודל, אנו מנרמלים תחילה כל וקטור ייצוג $\mathbf{x} \in \mathbb{R}^{D}$ לאורך יחידה ($\tilde{\mathbf{x}} = \mathbf{x} / \max(\lVert \mathbf{x} \rVert_2, 10^{-12})$). על ספירת היחידה הזו, המסווג לומד מישור־על מפריד אחד לכל מין יעד (<span dir="ltr">One-vs-Rest</span>):

</div>

<div dir="ltr" align="left">

$$f(\mathbf{x}) = \mathbf{w}^\top \tilde{\mathbf{x}} + b = \sum_{j=1}^{D} w_j \tilde{x}_j + b$$

</div>

<div dir="rtl" align="right">

* **משמעות גיאומטרית:** הווקטור $\mathbf{w} \in \mathbb{R}^{D}$ ניצב תמיד למישור ההחלטה $\mathcal{H}_0 = \{\tilde{\mathbf{x}} : \mathbf{w}^\top \tilde{\mathbf{x}} + b = 0\}$, והמישור כולו מוזז מראשית הצירים במרחק אוקלידי מסומן של $-b / \lVert \mathbf{w} \rVert_2$ לאורך כיוון היחידה $\hat{\mathbf{u}} = \mathbf{w} / \lVert \mathbf{w} \rVert_2$.
* **משמעות אקוסטית:** וקטור המשקולות $\mathbf{w}$ פועל כמסנן חכם — הוא מעניק משקל חיובי ($w_j > 0$) לצירים שמייחדים את ציפור המטרה, מאפס ($w_j \approx 0$) צירי רעש סביבתי משותפים, ומעניש ($w_j < 0$) צירים של מינים שכנים מבלבלים.

### 2.2 מקסום רוחב השוליים, פונקציית ה־<span dir="ltr">`Squared-Hinge`</span> ודלילות וקטורי התמך
המרחק האוקלידי המסומן של כל נקודה $\tilde{\mathbf{x}}_i$ ממישור ההחלטה הוא $f(\mathbf{x}_i) / \lVert \mathbf{w} \rVert_2$. תחת הנרמול הקנוני של גבולות השוליים בערכים $\pm 1$ (פאנל <span dir="ltr">A</span> למעלה), רוחב "הכביש הנקי" בין המחלקות הוא:

</div>

<div dir="ltr" align="left">

$$\text{Margin Width} = \frac{(+1) - (-1)}{\lVert \mathbf{w} \rVert_2} = \frac{2}{\lVert \mathbf{w} \rVert_2}$$

</div>

<div dir="rtl" align="right">

הגדלת רוחב הכביש שקולה למזעור $\frac{1}{2}\lVert \mathbf{w} \rVert_2^2$. עבור תיוגים $\tilde{y}_i \in \{-1, +1\}$ ומשתני רפיון $\xi_i = \max(0, 1 - \tilde{y}_i f(\mathbf{x}_i))$, ומכיוון שמספר דוגמאות האימון גדול בהרבה מהמימד ($N \approx 35{,}000 \gg D = 1{,}280$), אנו פותרים את הבעיה **במישור הפרימאלי (<span dir="ltr">`dual=False`</span>)** עם $D + 1 = 1{,}281$ נעלמים בלבד:

</div>

<div dir="ltr" align="left">

$$\min_{\mathbf{w}, b} \; J(\mathbf{w}, b) = \frac{1}{2}\lVert \mathbf{w} \rVert_2^2 + C \sum_{i=1}^{N} \max\bigl(0,\, 1 - \tilde{y}_i(\mathbf{w}^\top \tilde{\mathbf{x}}_i + b)\bigr)^2$$

</div>

<div dir="rtl" align="right">

1. **חלקות וקמירות חזקה:** הריבוע הופך את פונקציית המטרה לגזירה ברציפות ($C^1$) וקמורה בחוזקה ($\nabla^2 J \succeq I_D$), ולכן קיים לה **מינימום גלובלי יחיד** שמתקבל במהירות באלגוריתמי ניוטון / <span dir="ltr">`L-BFGS`</span>.
2. **מדוע אי־האיזון הכבד (`1:140`) אינו מציף את המודל?** השוואת הגרדיאנט לאפס ($\nabla_{\mathbf{w}} J = \mathbf{0}$) נותנת:

</div>

<div dir="ltr" align="left">

$$\mathbf{w}^* = \sum_{i \in \mathcal{A}} \alpha_i \, \tilde{y}_i \, \tilde{\mathbf{x}}_i, \qquad \alpha_i = 2C\bigl(1 - \tilde{y}_i f(\mathbf{x}_i)\bigr) > 0, \qquad \mathcal{A} = \{i : \tilde{y}_i f(\mathbf{x}_i) < 1\}$$

</div>

<div dir="rtl" align="right">

כל מקטע רקע קל שנמצא מחוץ לשוליים ($f(\mathbf{x}_i) \le -1$ — מעל `34,300` מקטעים!) מקבל משקל $\boldsymbol{\alpha_i = 0}$ **מדויק**, והמישור נקבע אך ורק על־ידי כמה מאות וקטורי התמך הקשים שעל הגבול.

---

## 3. מניעת דליפת הקלטות, כיול <span dir="ltr">Platt</span> מחוץ־לקפל ומדד ה־<span dir="ltr">`PR-AUC`</span>

1. **אפס דליפת הקלטות (<span dir="ltr">`Zero Recording Leakage`</span>):** גם בחלוקת ה־`70% / 30%` החיצונית וגם בולידציה הצולבת הפנימית (<span dir="ltr">`Stratified Recording-Group 5-Fold CV`</span>), כל המקטעים מאותה הקלטת מקור מוחזקים תמיד יחד באותו צד. על הציונים מחוץ־לקפל $f_{\text{oof}}(\mathbf{x}_i)$ אנו בוחרים את $C^* \in \{0.01, 0.1, 1.0, 10.0\}$ שממקסם את ה־<span dir="ltr">`PR-AUC`</span>.
2. **כיול <span dir="ltr">Platt</span> עם החלקה בייסיאנית ב־<span dir="ltr">`BFGS`</span>:** על ציוני $f_{\text{oof}}$ אנו מאמנים סיגמואיד כיול עם המטרות המוחלקות $t_+ = \frac{N_+ + 1}{N_+ + 2}$ לחיוביים ועם $t_- = \frac{1}{N_- + 2}$ לשליליים (למניעת התבדרות $\beta_1 \to \infty$), וגוזרים סף אנליטי סגור לכל רמת ביטחון $p^*$:

</div>

<div dir="ltr" align="left">

$$P(y=1 \mid \mathbf{x}) = \frac{1}{1 + \exp\bigl(-(\beta_0 + \beta_1 f(\mathbf{x}))\bigr)} \quad \Longrightarrow \quad f^* = \frac{\ln\left(\frac{p^*}{1 - p^*}\right) - \beta_0}{\beta_1}$$

</div>

<div dir="rtl" align="right">

3. **מדוע <span dir="ltr">`PR-AUC`</span> ולא <span dir="ltr">`ROC-AUC`</span>?** ביחס של `1:140` (`106` חיוביים מול `14,968` שליליים בבולבול), מודל עם `90` פגיעות ו־`300` התראות שווא מקבל <span dir="ltr">`ROC-AUC ≈ 0.99`</span> למרות שהדיוק האמיתי שלו הוא `23.1%` בלבד! במדד ה־<span dir="ltr">`PR-AUC`</span> אין <span dir="ltr">`TN`</span> במכנה, ואנו מחשבים אותו באינטגרציית מדרגות ימנית מדויקת עם איחוד ציוני תיקו:

</div>

<div dir="ltr" align="left">

$$\text{PR-AUC} = \sum_{k=1}^{M} (R_k - R_{k-1}) \cdot P_k, \qquad R_k = \frac{\text{TP}_k}{N_+}, \quad P_k = \frac{\text{TP}_k}{\text{TP}_k + \text{FP}_k}$$

</div>

<div dir="rtl" align="right">

---

## 4. הדגמת שלושת גרפי ההערכה על בולבול צהוב־שת (*<span dir="ltr">White-spectacled Bulbul</span>*)

בבולבול צהוב־שת, המעבר ל־<span dir="ltr">`Linear SVM`</span> מקפיץ את <span dir="ltr">`Test PR-AUC`</span> בגרסה `v2.4` מ־`0.228` (אוקלידי) ומ־`0.566` (קוסינוס) אל **`0.942`**, ובגרסה `v3.0` אל **`0.949`**:

![גרף 1: היסטוגרמת המרווחים וכיול Platt](figures/bulbul_svm_l2_fig1.png)

![גרף 2: שחזור Fig. 6C וסריקת ספים](figures/bulbul_svm_l2_fig2.png)

![גרף 3: שחזור Fig. 6B ומיפוי המינים המבלבלים](figures/bulbul_svm_l2_fig3.png)

---

## 5. ארבע מסקנות מרכזיות משלב האימון (לקראת המעבר לאגמון החולה בדוח ב')

1. **חוק המעבר מתוך מקרה הקצה של הקורמורן הגמדי (<span dir="ltr">`Pygmy Cormorant`</span>):** המין היחיד מתוך `96` שבו ה־<span dir="ltr">SVM</span> נכשל (<span dir="ltr">`AP = 0.005`</span>) נותר באימון עם **הקלטת מקור אחת בלבד (`7` מקטעים)** ולכן ביצע <span dir="ltr">*Shortcut Learning*</span> על רעש הרקע שלה. **הכלל המתודולוגי:** עבור `1–2` הקלטות משתמשים בדמיון קוסינוס רב־ייחוסי; החל מ־`3+` הקלטות (`95/96` מהמינים), ה־<span dir="ltr">`Linear SVM`</span> מנצח בנוק־אאוט.
2. **על הקלטות <span dir="ltr">Xeno-Canto</span> נקיות, ה־<span dir="ltr">SVM</span> סוגר את הפער בין `v2.4` ל־`v3.0`:** שתי הגרסאות מגיעות לביצועים כמעט זהים (`0.9201` מול `0.9245`) כי המישור הלינארי מסנן את צירי הרעש העודפים של `v2.4` (*בדוח ב' נראה כיצד השוויון הזה נשבר במעבר להקלטות השדה של אגמון החולה!*).
3. **התאמה אוטומטית של $C^*$ למורכבות השירה:** מינים סטריאוטיפיים (כמו גדרון) בוחרים $C = 0.01$, בעוד שמינים מגוונים בוחרים $C \in \{1.0, 10.0\}$.
4. **שמירת בנק משקולות מוכן לפריסת שדה (<span dir="ltr">`LinearSVMBank`</span>):** כל `192` המישורים נשמרו בקובצי <span dir="ltr">`svm_weights_v2.npz`</span> ו־<span dir="ltr">`svm_weights_v3.npz`</span> (`< 1 MB` יחד), המאפשרים לדרג אלפי מקטעי שדה בכפל מטריצות יחיד — כפי שהרצנו על מאגר **אגמון החולה** ב**דוח ב'**.

</div>
