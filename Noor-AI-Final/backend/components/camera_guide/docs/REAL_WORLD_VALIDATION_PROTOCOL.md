# Gentle Camera Guide — real smartphone validation protocol (v0.3.0)

**Status: NOT YET EXECUTED.** No labeled real smartphone dataset exists for this project as of 12 Dec 2026.
All accuracy numbers in the v0.2.0/v0.3.0 reports come from Berkeley BSDS300 photos with *synthetic*
blur and darkening. Real-world performance is unknown until this protocol is run.

## 1. Purpose
Measure how often the guide gives correct advice on frames that a blind or low-vision user would
actually capture with a phone, and choose (or confirm) the `min_confidence` threshold for the
"uncertain" state using real data instead of synthetic data.

## 2. Consent, privacy and ethics
- Capture only scenes the photographer owns or has permission to photograph. No faces of
  non-consenting people, no screens showing personal data, no documents with names, IDs or addresses,
  no house numbers or car plates. Blur or crop them out *before* sharing, or discard the photo.
- Every contributor signs a short consent note (name, date, "I allow these photos to be used to test
  the Noor AI camera guide inside the SIC 2026 team; they will not be published").
- Store photos only in the team's private drive folder. Never upload them to public sites, Colab
  notebooks shared publicly, or GitHub. Delete them at the end of the project if consent says so.
- Strip GPS: on Android/iOS turn off location tagging for the camera, or remove EXIF location before upload.

## 3. Devices and people
- At least **3 different phones** (e.g. one recent Android flagship, one budget Android, one iPhone).
- At least **3 photographers**; ideally at least one is a blind or low-vision user (with a sighted
  helper for safety), because their framing and motion differ from sighted users.

## 4. What to capture (target 300 photos, minimum 150)
Capture with the phone's default camera app, default settings, no filters, no HDR edits afterwards.
Use the same subjects across conditions where possible (e.g. take a sharp, a shaky and a dark shot
of the same cup) so the pairs are comparable.

| Condition | Target | How to capture |
|---|---|---|
| Usable – normal light | 60 | Hold steady, normal indoor or daylight |
| Usable – hard but OK | 30 | Textured surfaces (brick, carpet, grass, gravel), text/labels, dim but readable rooms, backlit window |
| Blurry – hand motion | 40 | Move the phone during capture (sideways swipe, small shake) |
| Blurry – out of focus | 30 | Very close to the object (< 8 cm), or tap-to-focus on the background |
| Blurry – mild | 20 | Slight shake that a sighted person would still call "a bit soft" |
| Too dark – low light | 40 | Room with lights off and curtains drawn, evening outdoors, inside a cupboard |
| Too dark + blur | 20 | Low light with motion |
| Mixed/edge cases | 20 | Finger partly over the lens, strong glare, very bright/overexposed, mostly blank wall |
| Optional: real Noor frames | any | Frames captured through the Noor app camera path (same resolution/compression the app sends) |

Spread captures over at least 15 different scenes (kitchen, street, office, bedroom, shop shelf, …).
Name files `phone-person-scene-NNN.jpg`, e.g. `A15-mona-kitchen-003.jpg`.

## 5. Labeling
- **Labels:** `usable`, `blurry`, `too_dark`, plus `exclude` for photos that break the privacy rules.
  For "too dark AND blurry" use `too_dark` (same convention as training). For overexposed/glare
  photos use `usable` if objects are recognisable, otherwise record `other` (not scored, analysed separately).
- **Question the labeller answers:** *"Could a sighted helper recognise the main object in this photo
  without asking for a new one?"* Yes → usable. No, because it is smeared/soft → blurry.
  No, because it is too dark → too_dark.
- **Two independent labellers** per photo, labelling blind (no model output visible).
  Disagreements are resolved by a third person; keep the original two labels.
- Report inter-rater agreement (raw % and Cohen's kappa). If kappa < 0.6 the labels themselves are
  unreliable — refine the instructions before scoring the model.
- Record in `labels.csv`: `file, phone, person, scene, condition_intended, label_a, label_b, label_final, notes`.

## 6. Splits (prevent tuning on the test set)
- Split **by scene**, not by photo: 30% of scenes → `calibration`, 70% → `test`.
- Use `calibration` only to choose `min_confidence` / temperature (§7). Never look at `test`
  results until the settings are frozen. Never use any of these photos for training.

## 7. Running the evaluation
```bash
python tools/evaluate_folder.py --model model --labels labels.csv --images photos/ --out results/
```
The script (included) produces per-photo outputs, the confusion matrix, macro-F1, coverage
(share not "uncertain"), selective accuracy (accuracy on classified photos), and per-phone/per-condition
breakdowns for: the CNN alone, the threshold rule alone, and the v0.3.0 hybrid.

## 8. Acceptance criteria (proposed, to be agreed by the team)
| Metric on real `test` photos | Minimum to enable advisory in a user trial |
|---|---|
| Selective accuracy of "classified" answers | ≥ 90% |
| "usable" photos wrongly called blurry/too_dark (false alarm rate) | ≤ 10% |
| Coverage (not uncertain) | ≥ 60% |
| too_dark recall | ≥ 90% |
| No class with F1 < 0.75 | — |
If criteria fail: keep the guide disabled or advisory-only with "uncertain" wording, and fine-tune
on a *separate* real training set collected the same way (new scenes).

## 9. Reporting
Report numbers with 95% confidence intervals (Wilson interval for accuracies), the number of photos,
phones and scenes, and show 10–20 example errors. State clearly which results are real-world and
which are synthetic.
