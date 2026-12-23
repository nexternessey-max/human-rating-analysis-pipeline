# Human Rating Analysis Pipeline

This project is part of my MSc dissertation (LD7236) at Northumbria University.
Author: Chinonso Ernest Efughi.

## The question
People watched AI generated videos and scored them. Can their scores for picture quality and for matching the text prompt predict their score for consistency?

I use consistency (do objects and people stay the same during a clip?) as a rough stand in for story coherence. It does not measure a full story.

## What the code does
1. Removes rows that cannot be used, and counts them.
2. Checks how closely the scores move together.
3. Tests how well simple models predict the consistency score for prompts they have not seen.
4. Saves the results.

## What I found
On 658 videos from the test set:
- Picture quality had a moderate link with consistency (0.572).
- Matching the prompt had a weak link (0.263).
- The best model was off by about 0.58 points on a 1 to 4 scale. Always guessing the average was off by 0.73.

So these two scores tell us something about consistency, but not everything.

## How to run it
You need Python. In a terminal, inside this folder:

```
pip install -r requirements.txt
python rating_pipeline.py videofeedback_test_ratings.csv config_videofeedback.json outputs
```

In Google Colab, put `!` before each command.

## How to test it
```
python -m unittest -v test_pipeline test_support_tools
```
You should see 27 tests and `OK`.

## Main files
| File | What it is |
|---|---|
| `rating_pipeline.py` | The main program |
| `config_videofeedback.json` | Its settings |
| `videofeedback_test_ratings.csv` | Scores used for the main results |
| `videofeedback_train_ratings.csv` | A larger set, used to check the results |
| `check_data.py` | Downloads and inspects the data |
| `coding_agreement.py` | Compares two rounds of my coding |
| `coding_sheet_v1.csv` | My first round of coding only |
| `Coding_Guide_v1.docx` | The rules I used for coding |
| `test_pipeline.py`, `test_support_tools.py` | The tests |
| `outputs/` | Saved results |

## Limits
- The videos are short clips from single video models, not from agentic AI systems.
- The second round of coding and the final codes are not in this repository, so the agreement figures in my dissertation cannot be checked here.
- Bad input, such as text where a score should be, can give an unclear error.
- Misspelt coding labels are not detected.

## Data
VideoFeedback by He et al. (2024): `TIGER-Lab/VideoFeedback` on Hugging Face, Apache 2.0 licence. No videos are stored here.

## Use of AI
AI helped answer some questions while researcher was drafting `test_support_tools.py` and this README.
