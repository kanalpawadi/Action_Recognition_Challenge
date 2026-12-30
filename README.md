# Exercise classifier

Takes a video and predicts jump_rope, jumping_jack, lunge or squat.

**Live demo:** https://actionrecognitionchallenge-6k.streamlit.app/ (it may need a few minutes to wake up)

## Set up (Python 3.10, PowerShell)

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt

The trained classifier is included. The first prediction downloads the pretrained network (120 MB).

The videos are not in this repository. To rebuild from them, put the challenge's `dataset` folder at `data/action-recognition-challenge-main/dataset`. Without them, train.py, evaluate.py and unknown.py still run from the saved features (`*.npz`).

## Run (from this folder)

    .venv\Scripts\python.exe predict.py path\to\video.mp4
    .venv\Scripts\python.exe app.py         # demo page at http://127.0.0.1:8765
    .venv\Scripts\python.exe train.py       # cross-validate, fit, save
    .venv\Scripts\python.exe evaluate.py    # score the 12 test clips

    .venv\Scripts\python.exe -m streamlit run streamlit_app.py    # online version, run locally

Delete features_train.npz and features_test.npz after changing features.py.

## How it works

1. Take 5 overlapping windows of 16 frames, each covering about 1.3 seconds.
2. A frozen R(2+1)D-18, pretrained on Kinetics-400, turns each window into 512 numbers. Average them.
3. A logistic regression, trained on the 28 training clips, picks the class.

Nothing in the big network is trained: 28 clips are too few to do that safely.

## Results

| Check | Accuracy |
|---|---|
| Guessing | 25% |
| Cross-validation on 28 training clips (7 folds, 5 repeats) | 90% |
| Test set | 12/12 correct labels (95% interval 74% to 100%) |

The model was chosen without using the test clips. They were scored once for the result above, then again after the "not sure" check was added, to count how many it accepts. The labels were the same and nothing was tuned on them.

## How far to trust it

- 12 clips is a tiny test. About 90% is a fairer expectation than 100%, for similar clips.
- That 90% is slightly optimistic: C was chosen using the same cross-validation, from 4 values.
- The percentages predict.py prints are low (26% to 54% on test clips) because of strong regularization. Use them to rank classes, not as the chance of being right.
- It can answer "not sure", but it misses many exercises it has never seen (see below).
- Kinetics-400 already includes squat, lunge and skipping rope, which helps. Both datasets come from web video, so overlap with these clips is possible and was not checked.
- It may use the background as a clue: most lunges here are in gyms, most jumping jacks outdoors.

## Does motion help?

Same 28 training clips, folds and classifier for every row (`baseline.py`). The test clips were not used.

| Features | Cross-validated accuracy |
|---|---|
| Guessing | 25% |
| ResNet-18, 1 frame | 32% |
| ResNet-18, 5 frames averaged | 37% |
| R(2+1)D, motion removed (one frame repeated 16 times) | 63% |
| R(2+1)D, real video | 90% |

- Motion: 63% to 90% uses the same network and weights, so the gain comes from giving it real movement.
- Pretraining: 37% to 63% has no motion in either row. It mostly reflects a network pretrained on human actions instead of photos, though the architecture differs too.
- A still "video" is unusual input for R(2+1)D, so 27 points may overstate the motion effect.
- With 28 clips, one clip is worth 3.6 points. The large gaps matter; small ones do not.

To rerun: `baseline.py resnet`, `baseline.py static`, then `baseline.py`.

## Answering "not sure"

A clip is accepted only if its features are close enough (cosine similarity) to the average training clip of at least one exercise. The threshold rejects about 1 in 10 held-out training clips. Low confidence was tried first and was much worse at spotting unseen exercises.

| Check | Result |
|---|---|
| Hide one exercise, then show it as an unknown (`unknown.py`) | 16/28 flagged (57%) |
| Test clips wrongly flagged | 1/12 (its label was correct) |
| 4 synthetic videos (still image, noise, moving ball, panning image) | 4/4 flagged |

- The rule was the best of 8 compared on these same training clips, so 57% is somewhat optimistic.
- It has not been tested on real videos of other activities.
- To catch more unknowns, raise REJECT in unknown.py and rerun train.py. More real exercise clips will then be flagged too.

## Deploy on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io with GitHub and choose Create app.
2. Repository `kanalpawadi/Action_Recognition_Challenge`, branch `main`, main file `streamlit_app.py`.
3. In Advanced settings choose **Python 3.12**. The CPU-only PyTorch builds in requirements.txt are for that version.
4. Deploy. The app used about 1.45 GB of memory at its peak in a local Windows test.

## Data and credits

Clips come from UCF101: K. Soomro, A. R. Zamir and M. Shah, *UCF101: A Dataset of 101 Human Actions Classes From Videos in The Wild*, CRCV-TR-12-01, 2012. Pretrained networks come from torchvision. Built with help from Claude Code.
