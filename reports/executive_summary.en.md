# Executive summary — TikTok verification-status analysis

**Purpose.** Explore video characteristics associated with account verification, as an intermediate step towards a separate claims-versus-opinions classifier.

**Method.** The learner-supplied synthetic CSV contains 19,382 rows; 19,084 complete, unique records remain. A stratified 20% holdout (3,817 observations) retains the original class distribution. Minority upsampling, feature selection, encoding and scaling are restricted to training. Logistic regression uses claim status, author ban status, duration, text length and log-transformed view count.

| Measure | Value |
|---|---:|
| Accuracy | 53.13% |
| Majority-only accuracy | 93.71% |
| Balanced accuracy | 66.05% |
| ROC AUC | 0.665 |
| Average precision | 0.103 |
| Verified precision | 10.02% |
| Verified recall | 80.83% |
| Verified F1 | 0.178 |

Confusion matrix (actual rows / predicted columns, not verified then verified): [[1834,1743],[46,194]].

**Conclusion.** The model finds 194 of 240 verified-account videos, but produces 1,743 false positives. Opinion posts have adjusted modeled odds 5.17 times claim posts. This is association, not causation. Verification is not a proxy for truthfulness.

**Recommendation.** Do not deploy this model as a moderation or verification decision system. Investigate threshold selection, independent creator-level validation, probability calibration and availability of claim/ban information at prediction time. Build a separate claims classifier without using labels that would be unavailable when predicting. Independent AI-assisted study, not an official course solution.
