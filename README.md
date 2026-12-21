# Trustworthy AI Security Suite

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25460757.svg)](https://doi.org/10.5281/zenodo.25460757)

Free, open tools that keep AI-based cloud security accurate, fair, and hard to trick.
Built on a laptop with no GPU. All five tools have a working first version.

## Status
- Tool 1: Self-updating threat detector (done, tested on two datasets, with a baseline comparison)
- Tool 2: Fairness check (done)
- Tool 3: Early warning system (done, with an adaptive version)
- Tool 4: Harmful content detector (done, English, French, Arabic)
- Tool 5: Attack test kit (done)

Each tool lists its limits below. These are first versions and research prototypes, not products.

---

## Tool 1: Self-updating threat detector
A threat detector trained on old attacks quietly fails when new attack types appear. In my test it caught 100% of the attacks it was trained on, then 0% to 1% of the new ones, while false alarms stayed low. Nothing looked wrong on a dashboard.

What Tool 1 does:
1. Checks if incoming traffic has changed, without needing labels.
2. Checks how the current model does on a small labeled slice.
3. If either check raises an alert, trains a new model.
4. Tests the old and new models side by side.
5. Switches only if the new one is clearly better, and logs every decision.

Step by step, that is the whole pipeline. In my baseline comparison (below), it performed about the same as simply retraining every day.

### Results on CIC-IDS2017 (share of attacks caught)
| Day | Never updated | Self-updating pipeline |
|---|---|---|
| Wednesday | 0% | 99.7% |
| Thursday | 0% | 94.1% |
| Friday | 0.9% | 99.6% |

With less labeled data (5% / 2% of the day): Wednesday 98.4% / 96.0%, Thursday 83.4% / 74.3%, Friday 99.1% / 99.1%. The weak spot is a day with very few labeled attacks (Thursday had 11 and 5).

Rare-attack weighting reduced missed attacks from 88 to 66 (of 23,388) with about the same false alarms. Bot attacks stayed the weakest type (67.1% to 72.4%, not a clear gain).

### Second dataset check: CSE-CIC-IDS2018
Same method and same settings as the first dataset, with no tuning afterwards. First model trained on Wed 14-02 (FTP and SSH brute force), then five later days. A never-updated model caught 0% on four days and 23% on one.

| Day | 20% labeled | 5% labeled | 2% labeled | Attacks in labeled slice (20% / 5% / 2%) |
|---|---|---|---|---|
| Thu 15-02 (DoS) | about 100% | 99.9% | 99.8% | 3,010 / 752 / 301 |
| Fri 16-02 (DoS) | 99.8% | 99.8% | 99.8% | 34,410 / 8,602 / 3,441 |
| Wed 21-02 (DDoS) | about 100% | about 100% | 99.9% | 39,343 / 9,836 / 3,934 |
| Thu 22-02 (web attacks) | 41% | 18% | 14% | 21 / 5 / 2 |
| Fri 02-03 (Bot) | about 100% | about 100% | 99.9% | 16,419 / 4,105 / 1,642 |

The pipeline worked on four of five days, even with 2% labeled. It failed on the web attack day, which had only 2 to 21 labeled attacks (and only 61 to 76 in the test). Rare new attack types with few examples are the weak spot on both datasets.

### Baseline comparison: is the pipeline better than retraining every day?
Four options on the same data and the same frozen settings: never update, retrain every day on the labeled slice (no alarms), drift alarm only (label-free check, switch right away), and the two-alarm pipeline. Share of attacks caught:

| Dataset, labeled share | Never update | Retrain daily | Drift alarm only | Two-alarm pipeline |
|---|---|---|---|---|
| CIC-IDS2017, 20% (Wed / Thu / Fri) | 0 / 0 / 0.9% | 99.7 / 94.1 / 99.6% | 99.7 / **0.0** / 99.7% | 99.7 / 94.1 / 99.6% |
| CIC-IDS2017, 5% | 0 / 0 / 0.8% | 98.4 / 83.4 / 99.1% | same as daily | same as daily |
| CIC-IDS2017, 2% | 0 / 0 / 0.8% | 96.0 / 74.3 / 99.1% | same as daily | same as daily |
| CSE-CIC-IDS2018, 20% (5 days) | 0 / 23 / 0 / 0 / 0% | 100 / 100 / 100 / 41 / 100% | same as daily | 100 / 99.8 / 100 / 41 / 100% |
| CSE-CIC-IDS2018, 2% | 0 / 23 / 0 / 0 / 0% | 99.8 / 100 / 99.9 / 14.5 / 99.9% | same as daily | 99.8 / 99.8 / 99.9 / 14.5 / 99.9% |

Findings:
- Retraining every day matched the two-alarm pipeline within about 0.2 points in every test. It needs the same amount of labeling, because the pipeline's health check also needs a labeled slice every day.
- The label-free drift alarm alone missed one day (CIC-IDS2017 Thursday, 20% labeled: 0% caught). The labeled health check caught it. I added that check after seeing the miss.
- On CSE-CIC-IDS2018 Friday 16-02 the pipeline's side-by-side test blocked a switch, which cost 0.2 points of recall and a few false alarms (13 vs 4 at 20% labeled).
- Every option failed on web attacks with only 2 to 21 labeled attacks (41% and 14.5%). That day needs more labeled examples.
- So the pipeline does not beat simple scheduled retraining on these data. Every test day contained new attack types, so I could not test whether the alarms save work on a calm day.

---

## Tool 2: Fairness check
Checks whether the detector works equally well for different kinds of traffic (grouped by service type), with 95% ranges so small groups are not over-read.

| Group | Share of attacks caught | Attacks |
|---|---|---|
| Web | 0.996 | many |
| Other | 0.997 | many |
| File and mail | 0.962 (range 0.870 to 0.989) | 52 |

DNS and Remote login had too few attacks to compare.

Findings:
- The gap between best and worst group is small (0.036) but real by the range test.
- Giving each group its own alert threshold did not close the gap. It made File and mail worse in the first version, so it is used only for the two large groups.
- The weakness follows attack type, not service type. Bot attacks are the real weak spot: 25 of 76 missed, which is 28% of all misses. File and mail holds only port scans.

---

## Tool 3: Early warning (CSE-CIC-IDS2018)
Traffic is grouped into 10-second windows. A model trained on the other four days scores each window, and an alarm fires when two windows in a row score high. Every attack type was new to the model.

| Result | Number |
|---|---|
| Attack periods alarmed within 50 seconds of starting | 9 of 11 |
| Missed | 1 (LOIC-UDP, only 1,730 attack flows) |
| Late | Bot: alarm after 33 minutes, only 2% of its windows flagged |
| False alarms | 3 on one day, 0 on the others |
| Advance warning before attacks start | None found (AUC 0.45 to 0.62, from 3 to 24 windows per day) |

Early detection works for floods and fails on quiet attacks. This is early detection, not prediction.
Note: this dataset's timestamps use a 12-hour clock with no AM/PM. The script corrects this, and `check_timestamps.py` checks it.

### Adaptive early warning
An analyst labels the day from the start until 15 minutes after the first attack begins. The model learns from that, and is tested only on what comes after.

| Day | Before | After labeling |
|---|---|---|
| Fri 02-03 (Bot) | 2% of attack windows flagged | 75% |
| Wed 21-02 (LOIC-UDP and HOIC) | 66% | 95% |
| Thu 15-02 (GoldenEye, Slowloris) | 16% | 23% |
| Wed 14-02, Fri 16-02 | about 99% to 100% | no change |

Labeling helps track a quiet attack that is already under way. It cannot help catch the first minutes of an attack. Results are from five days of one dataset.

---

## Tool 4: Harmful content detector (English, French, Arabic)
A simple detector that runs on a laptop CPU, tested on MLMA tweets and HateCheck test sentences. Two tasks: `any_toxic` (not purely "normal") and `severe` (hateful or abusive, my own definition).

| Result | Number |
|---|---|
| AUC, word counts, same language (English / French / Arabic) | 0.60 / 0.72 / 0.78 |
| AUC across languages, word counts | 0.38 to 0.57 (no skill) |
| AUC across languages, multilingual embeddings | 0.55 to 0.64 (weak) |
| Toxic Arabic tweets about women caught | 34.8% (others 89% to 92%) |
| Harmless statements about Muslims flagged as severe | 62% English, 72% French (women: 2%, 0%) |

Findings: the detector is weak, does not carry over between languages, misses some groups, and flags harmless statements about religious groups. Arabic tweets about women are labeled toxic less often (60% vs 84% and 75%), and at least 21 of the 89 toxic ones also carry a "normal" vote, so label noise is part of the story.

Safety note: the scripts print counts and scores only, never tweet text. The datasets contain offensive language and are not in this repository.

---

## Tool 5: Attack test kit
Simple, free tests of how well the earlier detectors hold up against evasion, poisoning, and spelling tricks. Runs on a laptop CPU, on my own models only.

| Test | Result |
|---|---|
| Network detector, slow-down x10 / padding +100% / one-feature change | 89.0% / 86.6% / 92.3% of attack flows still caught |
| Network detector, random noise 5% / 50% on every feature | 75.9% / 30.9% still caught |
| Poisoning, 10% / 20% / 40% of attack labels flipped | recall 98.0% / 94.9% / 73.6% (the health level fires only at 40%) |
| Text detectors, spelling tricks on 30% of words | word counts keep 88% to 97%, embeddings keep 72% to 99% |

These are simple, untargeted attacks and not worst-case ones, so the robustness scores are not guarantees. One result (French leet-speak, 99.5%) still needs a check on normal tweets.

---

## Limits
- Two network datasets, both from the same lab, so results may not carry to other networks.
- Test data comes from the same day as the update data, so scores are best-case.
- The labeled slice is 20% of each day in the main results, more than a real team would label. Smaller slices are shown above.
- The traffic-shape check missed Thursday on CIC-IDS2017. The labeled health check caught it, but I added that check after seeing the miss. I then tested it on CSE-CIC-IDS2018 with frozen settings.
- CIC-IDS2017 Thursday's test has only 136 attacks. CSE-CIC-IDS2018 Thursday 22-02 has only 61 to 76.
- Tool 3 cannot warn before an attack starts and is slow on quiet attacks.
- Tool 4: labels are noisy, "severe" is my own definition, no native-speaker review yet, and results are weak.
- Tool 5 tests only simple attacks, not worst-case ones.
- Both network datasets are known to contain labeling errors (Liu et al., 2022).
- The pipeline did not beat retraining every day. The health check was added after seeing a miss. "Drift alarm only" is my own version of a standard check, not a published detector.
- Every test day contained new attack types, so the alarms were never tested on a calm day.

## How to run
Setup (Mac, Python 3.14):
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install libomp        # XGBoost needs this on a Mac
```
Tools 4 and 5 use a second environment:
```
python3 -m venv .venv_nlp
source .venv_nlp/bin/activate
pip install -r requirements_nlp.txt
```

Data (not included, kept out of GitHub):
- CIC-IDS2017: download `MachineLearningCSV.zip` from the University of New Brunswick, put the 8 CSV files in `data/`.
- CSE-CIC-IDS2018: download the processed daily CSVs from registry.opendata.aws/cse-cic-ids2018 into `data2018/`.
- Tool 4 text data, into `data_text/`: MLMA (Hugging Face `nedjmaou/MLMA_hate_speech`), HateCheck English (github.com/paul-rottger/hatecheck-data), HateCheck French and Arabic (Hugging Face `Paul/hatecheck-french` and `Paul/hatecheck-arabic`).

Run, from the project folder:
- Tool 1 (all in `tool1_drift/`): `train.py`, `test_drift.py`, `retrain_experiment.py`, `drift_check.py`, `pipeline.py`, `rare_attack_experiment.py`, `pipeline_2018.py`, `baseline_compare.py`, `baseline_compare_2018.py`
  - Note: `baseline_compare_2018.py` needs `models/model2018_v1.joblib`, which `pipeline_2018.py` creates. Run that one first.
- Tool 2: `fairness_check.py`, `error_analysis.py` (in `tool2_fairness/`)
- Tool 3: `early_warning.py`, `check_timestamps.py`, `adaptive_early_warning.py` (in `tool3_early_warning/`)
- Tool 4 (use `.venv_nlp` for the last three): `peek_data.py`, `baseline_v2.py`, `embed_baseline.py`, `error_analysis_ar.py`, `hatecheck_test.py` (in `tool4_content/`)
- Tool 5: `network_attacks.py`, `text_attacks.py` (in `tool5_attack_tests/`)

Results and charts are written to `docs/`.

## Data and citations
- CIC-IDS2017 and CSE-CIC-IDS2018, Canadian Institute for Cybersecurity, University of New Brunswick. Sharafaldin, Lashkari, and Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," ICISSP 2018.
- Liu, Engelen, Lynar, Essam, and Joosen, "Error Prevalence in NIDS datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018," IEEE CNS 2022, DOI 10.1109/CNS56114.2022.9947235.
- MLMA (MIT license): Ousidhoum, Lin, Zhang, Song, and Yeung, "Multilingual and Multi-Aspect Hate Speech Analysis," EMNLP 2019.
- HateCheck (CC BY 4.0): Rottger et al., "HateCheck: Functional Tests for Hate Speech Detection Models," ACL 2021, and its multilingual version.

## License
MIT. See `LICENSE`.

## How to cite
Hasan, M. K. (2026). Trustworthy AI Security Suite (v0.3.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.25460757

Earlier versions: v0.2.0 (all five tools) https://doi.org/10.5281/zenodo.25443696, v0.1.0 (Tool 1 only) https://doi.org/10.5281/zenodo.23991518

## Author
Md Kamrul Hasan, M.S. Cybersecurity, California State University, Dominguez Hills, LA, CA, USA.