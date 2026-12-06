# Dataset card: Emotion-adaptive Generative UI study (Arrow)

Built 2026-12-06 by `python run.py dataset`. Every file here is generated: do not edit by hand.

## What it is
University students asked an AI chat assistant (**Arrow**) five fixed questions. Each answer existed in six "looks"
(paragraphs, visual, step by step, worked example, summary, simple). A laptop webcam estimated facial emotion
(YOLO11n, 8 classes + valence/arousal, ~10 Hz) and gaze (EyeTrax). When the face looked negative for 4 s the answer
switched to an unseen look and asked *Keep this view / Go back*; students could also switch themselves.
After each answer: satisfaction (1–7), which look helped most, one quiz question.

## Access
The data are anonymised (participant codes P01–P59 only, collectors as laptop codes, no images, audio or names), but
participants consented to public release only in group-level form. The per-person files listed below are therefore
**not in the public repository**; they are shared with researchers on request via Google Drive.

**Request:** e-mail a.irfan.29266@khi.iba.edu.pk with your name, affiliation and intended use. By using the data you
agree to: research and teaching use only; no attempt to identify any participant; no redistribution (refer others to
this card); cite the dataset paper. Place the files in `dataset/` to run every script in this repository.

Public in the repository: this card, the code that built the dataset, and aggregate results (`results/`, `papers/`).

## Counts
| | |
|---|---|
| Participants | 56 (age 21.6 ± 1.1, 18–24) |
| Programmes | Computer Science / IT 42, Other 10, Business 4 |
| Laptops (collection sites) | L1: 4, L2: 13, L3: 19, L4: 10, L5: 10 |
| Query interactions | 280 (5 per person) |
| Look changes | 822 (413 automatic, 409 manual) |
| Responses to changes | chosen 409, none 212, keep 155, back 46 |
| Satisfaction | 5.54 ± 1.19 (1–7) |
| Quiz | 203 / 280 correct |
| Session length | 7.7 min on average |

## Files
| File | One row per | Notes |
|---|---|---|
| `participants.csv` | person | demographics, query order, starting looks, laptop, screen, calibration, data quality, issues |
| `interactions.csv` | person × query | looks seen, switches, kept/back, reading time, time per look, satisfaction, preferred look, quiz, emotion summary |
| `adaptations.csv` | look change | trigger (auto/manual), from → to, response (keep/back/none/chosen), emotion snapshot in the 4 s before (`before_*`) |
| `questionnaires.csv` | answer | consent, demographics, ratings, quiz answers, favourite look, free comment |
| `looks.csv` | look shown | reason: initial / auto / manual / back |
| `markers.csv` | step start/end | consent, demographics, calibration, rest, q1–q5, final, debrief |
| `aoi.csv.gz` | block × snapshot | screen rectangle (0–1) of every answer block, e.g. `block:visual:3:chart-bar` |
| `timeline.csv.gz` | 100 ms | rest + reading only: query, look, face, 8 emotion probabilities, valence, arousal, gaze, gaze block, mouse, clicks, scrolls |

All time columns are **seconds since the participant's session start** (`t_rel` in the timeline).
Emotion classes: anger, contempt, disgust, fear, happy, neutral, sad, surprise.

## Privacy
No video, images, names or contact details were ever stored: the webcam frames were turned into numbers on the
laptop and discarded. Collector names are replaced by laptop codes. Free-text comments were checked and contain no
names. Every participant agreed to data retention at debrief (participants who decline are dropped automatically).

## Known issues (kept, not hidden)
| Participant | Issue |
|---|---|
| P04 | gaze calibration weak (error 0.285) |
| P10 | no look changes at all (no negative-face trigger and no manual switch), so no adaptation rows |
| P36 | gaze calibration weak (error 0.175) |
| P37 | gaze calibration weak (error 0.32) |
| P19 | gaze calibration weak (error 0.208) |
| P43 | gaze calibration weak (error 0.178) |
| P52 | gaze calibration weak (error 0.24) |
| P27 | gaze calibration weak (error 0.159) | screen size not recorded |
| P28 | gaze calibration weak (error 0.173) |
| P58 | collected as P33 (id also used on another laptop); renamed to folder id P58 |
| P59 | collected as P34 (id also used on another laptop); renamed to folder id P59 | gaze calibration weak (error 0.151) |
| P61 | gaze calibration weak (error 0.172) |

Rest (face baseline) length: P01–P04 had 30 s, everyone after 15 s (the protocol was shortened between sites).
