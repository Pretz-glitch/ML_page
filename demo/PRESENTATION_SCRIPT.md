# Five-minute demo script

Open `PAGE_Colab_Demo.ipynb` in Colab and run all cells before you present, so
the outputs are already on screen. Then walk through them in this order.

## 0:00–0:40 — The question

> "A water-quality station records 11 measurements a day. An unusual reading can
> mean the water changed, or one sensor channel failed. Detectors flag the day,
> but they do not say which channel lied. I test whether the explanation
> actually identifies the corrupted measurement."

Point at the title and the dataset line: 26,085 station-days, 37 stations,
Georgia, USA.

## 0:40–1:30 — Scaling and the injected fault

Scroll to Section 2 and 3.

> "Each feature is scaled by that station's own median and IQR, so an anomaly
> means unusual for this station. Then I inject a spike of six IQRs into one
> channel on one day."

Point at the red dot on the station series.

> "The label tells me the row, the feature and the fault type. That is the
> ground truth the explanation is scored against."

## 1:30–2:30 — Detection

Scroll to the live table in Section 4.

> "Mahalanobis reaches 0.995 AUC; Isolation Forest reaches 0.763 and a recall@k
> of 0.029. At a 2% prevalence, a good ranking can still give a useless review
> list."

Point out Extended IF closing most of the gap, and MAD beating standard IF on
spikes. That is the axis-parallel split argument.

## 2:30–3:30 — Attribution

Scroll to Section 5.

> "Same detector, three baselines. Simple occlusion makes Mahalanobis look
> mediocre: 0.622 top-1. Conditional occlusion reaches 0.995. The exact
> decomposition is 0.967."

> "So the explanation is not a property of the detector alone. A paper that
> reports IF explanations beating Mahalanobis explanations using simple
> occlusion is reporting an artefact of its baseline."

## 3:30–4:30 — Full benchmark and real record

Scroll to Section 6 and 7.

> "The full five-seed tables are here. On the unlabelled record the detectors
> disagree: Jaccard 0.123 to 0.620, and only 39 of 10,434 station-days are
> flagged by all three primary detectors."

Show the case-study figure.

> "A flag is a candidate for review, not a diagnosis."

## 4:30–5:00 — Close

> "The practical message is not 'use Mahalanobis'. It is: state the detector,
> the threshold, the occlusion baseline and the cross-check. Report
> prevalence-aware metrics. Treat every flag as a question, not an answer."

## Backup plan

If the Colab runtime fails during the demo, the notebook's outputs are already
saved if you ran it beforehand. Otherwise show:

- `results/tables/detection_summary.csv`
- `results/tables/faithfulness.csv`
- `results/figures/detection_heatmap.png`
- `results/figures/faithfulness.png`

These are committed to the repository and do not need Colab.
