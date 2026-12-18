# Face Recognition for Attendance: Siamese Networks, Logistic Regression and Fine-Tuning

Rayane Baghdad Jamai and Yousra Baarbi, Al Akhawayn University

A Siamese network compares an enrollment photo with a classroom photo, and a logistic regression predicts whether they show the same person. We compare a network trained from scratch, a frozen FaceNet, a fine-tuned FaceNet and ArcFace on Labeled Faces in the Wild (LFW), on clean photos and under 25 simulated classroom conditions.

**[Paper (PDF)](documentation/paper/paper.pdf)** · **[Paper (Word)](documentation/paper/paper.docx)** · **[Presentation](documentation/presentation/presentation.pptx)**

## Main results

| System | Accuracy, clean (%) | Mean accuracy, 25 degraded conditions (%) |
|---|---|---|
| Siamese CNN from scratch | 75.45 | not tested |
| FaceNet, cosine threshold | 99.32 | 94.62 |
| FaceNet + logistic regression | 99.20 | 94.16 |
| FaceNet fine-tuned | 99.22 | 96.21 |
| ArcFace, cosine threshold | 99.78 | 98.40 |
| ArcFace + logistic regression | 99.80 | 98.45 |
| ArcFace + logistic regression trained on degraded pairs | not tested separately | **98.81** |

Accuracies use the official LFW protocol: 6,000 pairs, 10 folds, no person in two folds.

![Accuracy under degradation](documentation/paper/figures/robustness.png)

## Experiments

The numbers follow the order of the paper. All experiments use the same data ([LFW](data/README.md)). No experiment uses a language model, so there are no prompts to list (see [prompts](prompts/README.md)).

| Experiment | Question | Data | Prompts | Notebook | Results | Paper |
|---|---|---|---|---|---|---|
| exp01 | What does the dataset look like? | All 13,233 photos | None | [notebook](notebooks/exp01_data_analysis.ipynb) | [results](results/exp01_data_analysis) | Sec. III-A, III-B |
| exp02 | How good is a pretrained FaceNet, and which face should be used? | 6,000 pairs; 1,680 people | None | [notebook](notebooks/exp02_facenet_baseline.ipynb) | [results](results/exp02_facenet_baseline) | Sec. IV-A |
| exp03 | Can a Siamese CNN be trained from scratch? | 6,000 pairs | None | [notebook](notebooks/exp03_siamese_cnn.ipynb) | [results](results/exp03_siamese_cnn) | Sec. IV-A |
| exp04 | Does logistic regression improve on a threshold? | 6,000 pairs | None | [notebook](notebooks/exp04_siamese_logistic_regression.ipynb) | [results](results/exp04_siamese_logistic_regression) | Sec. IV-A |
| exp05 | Does fine-tuning help? | 6,000 pairs; training photos degraded at random | None | [notebook](notebooks/exp05_finetuning.ipynb) | [results](results/exp05_finetuning) | Sec. IV-B |
| exp06 | How does ArcFace compare? | 6,000 pairs; 1,680 people | None | [notebook](notebooks/exp06_arcface_comparison.ipynb) | [results](results/exp06_arcface_comparison) | Sec. IV-C |
| exp07 | What happens under classroom conditions? | 6,000 pairs × 25 conditions | None | [notebook](notebooks/exp07_robustness.ipynb) | [results](results/exp07_robustness) | Sec. IV-D |
| exp08 | Can students be named in a class of 30? | 1,680 people; 158 people with 10+ photos | None | [notebook](notebooks/exp08_identification.ipynb) | [results](results/exp08_identification) | Sec. IV-E |

`notebooks/all_experiments_kaggle.ipynb` contains the eight experiments in one file, with the outputs of the run reported in the paper.

## Structure

```
data/            raw/ and processed/ (filled automatically), with the source of the dataset
prompts/         statement on prompts
notebooks/       executed notebooks, exp01 to exp08
src/             preprocessing, models, training and evaluation code
results/         one folder per experiment: CSV tables, figures and log
documentation/   paper (Word and PDF) and presentation
tests/           unit tests for src/
```

| Module in `src/` | Role |
|---|---|
| `data.py` | Dataset download, official pairs, identification splits |
| `faces.py`, `fast_mtcnn.py` | Face detection, cropping, FaceNet and ArcFace embeddings |
| `degrade.py` | The six classroom degradations |
| `siamese_cnn.py` | Siamese CNN trained from scratch |
| `pair_lr.py` | Pair features and logistic regression with nested cross-validation |
| `finetune.py` | End-to-end fine-tuning of FaceNet |
| `metrics.py`, `plots.py` | Evaluation and figures |
| `pipeline.py`, `start.py`, `config.py`, `status.py` | Shared steps and settings |

## Reproducing the results

Python 3.10 or later and an NVIDIA GPU are recommended.

```bash
pip install -r requirements.txt
pip install --no-deps facenet-pytorch
python -m pytest            # quick checks
python run_all.py           # all experiments in order
python run_all.py exp05     # one experiment
```

The dataset and the pretrained weights are downloaded on first use. Run exp01 to exp08 in order, because later experiments reuse saved embeddings and models. The whole study took about 2.5 hours on two Kaggle T4 GPUs.

## Notes on the results

- CSV files contain the tables shown in the notebooks, rounded to four decimals. Individual predictions were not kept, except the hardest mistakes in exp04; rerunning the notebooks regenerates them.
- In exp06 and exp07, "Siamese CNN" is the smaller of the two networks of exp03. It overfitted (52% accuracy) and is not discussed further in the paper.
- Classroom conditions are simulated on LFW. No photos of real students were used.
- Some LFW identities may also appear in the training data of the pretrained models.

## Credits

The Siamese CNN follows [adityajn105/Face-Recognition-Siamese-Network](https://github.com/adityajn105/Face-Recognition-Siamese-Network), and classification of embedding pairs was inspired by [T-rex007/Face_recognition](https://github.com/T-rex007/Face_recognition). Pretrained models come from [facenet-pytorch](https://github.com/timesler/facenet-pytorch) and [InsightFace](https://github.com/deepinsight/insightface), whose weights are released for non-commercial research. Claude (Anthropic) assisted with the code, the experiments and the writing.
