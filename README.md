# Speech Emotion Detection

## About the Project

This project explores how machine learning can be used to identify emotions from human speech. While people can usually tell whether someone sounds happy, sad, angry, or calm just by listening, teaching a computer to do the same is a much more challenging task.

The goal of this project was to build a model that can classify emotions from speech recordings by extracting meaningful audio features and training a machine learning classifier on those features.

This project was developed as part of my learning journey in machine learning, audio processing, and model evaluation.

---

## Dataset

The model was trained using the RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song) dataset.

The dataset contains speech recordings performed by professional actors expressing different emotions. Each audio sample is labeled with its corresponding emotion, making it suitable for supervised machine learning tasks.

This project currently uses four classes: neutral, happy, sad, and angry. RAVDESS emotion codes
01, 03, 04, and 05 map to those classes. Calm, fearful, disgust, and surprised recordings are not
currently included.

Neutral is less represented than the other three classes (96 neutral recordings versus 192 for
each of happy, sad, and angry). Because the available data is limited and neutral is already
underrepresented, expanding to additional classes was not performed for the current evaluation.

---

## Approach

The project follows a typical machine learning workflow for audio classification.

1. Audio files are loaded using Librosa.
2. Relevant speech features are extracted from each recording.
3. The extracted features are cleaned and prepared for training.
4. Important features are selected to reduce noise and improve performance.
5. Features are scaled before model training.
6. A Support Vector Machine (SVM) classifier is trained on the processed data.
7. The model is evaluated using standard classification metrics.

---

## Features Used

Rather than feeding raw audio directly into the model, several audio features are extracted to represent the speech signal in a more meaningful way.

### MFCCs

Mel-Frequency Cepstral Coefficients (MFCCs) are commonly used in speech recognition and audio analysis. They capture important characteristics of human speech and form the core feature set of this project.

### Delta MFCCs

These features represent the rate of change of MFCC values over time and help capture speech dynamics.

### Delta-Delta MFCCs

These capture the acceleration of feature changes and provide additional temporal information.

### Statistical Features

Summary statistics such as mean and standard deviation are used to create a compact representation of the extracted audio features.

---

## Model

A Support Vector Machine (SVM) classifier was used for emotion classification.

SVM was chosen because it performs well on high-dimensional datasets and often provides strong results for classification problems where the number of features is relatively large.

---

## Workflow

RAVDESS Audio Dataset

↓

Audio Loading (Librosa)

↓

Feature Extraction

(MFCC, Delta MFCC, Delta-Delta MFCC)

↓

Feature Selection

↓

Feature Scaling

↓

Train-Test Split

↓

SVM Training

↓

Model Evaluation

↓

Emotion Prediction

---

## Results

The Phase 2 model was evaluated with a speaker-independent, actor-based split. Actors 01-20
(560 recordings) were used for training and grouped cross-validation. Actors 21-24 (112 recordings)
were held out for final testing. No actor appears in both splits.

Hyperparameter tuning used five-fold `StratifiedGroupKFold` and only the training actors. Feature
selection and scaling are fitted inside the pipeline for each training fold. The held-out test actors
were used once after model selection.

### Model Performance

- Model: RBF Support Vector Machine
- Selected parameters: `C=10`, `gamma=0.001`, `class_weight="balanced"`, `SelectKBest(k=120)`
- Grouped cross-validation macro F1: 0.6242
- Held-out accuracy: 0.6250
- Held-out macro precision: 0.5630
- Held-out macro recall: 0.5703
- Held-out macro F1: 0.5563

Per-class held-out F1 scores:

- Angry: 0.8052
- Happy: 0.5763
- Neutral: 0.2308
- Sad: 0.6129

Confusion matrix, in Angry, Happy, Neutral, Sad order:

```text
[[31,  1,  0,  0],
 [11, 17,  1,  3],
 [ 1,  4,  3,  8],
 [ 2,  5,  6, 19]]
```

The saved pipeline is `artifacts/emotion_pipeline.joblib`. Complete measured results are in
`artifacts/evaluation_results.json`. These results are not claimed as a general RAVDESS
benchmark and may vary with changes to feature extraction or actor selection.

## Training

Run the speaker-independent training and evaluation workflow from the repository root:

```powershell
python -m src.models.train
```

## What I Learned

Working on this project helped me gain practical experience in:

* Audio signal processing
* Feature engineering
* Machine learning pipelines
* Model evaluation
* Speech emotion recognition
* Using Librosa for audio analysis
* Organizing machine learning projects with Git and GitHub

It was also my first deeper exposure to working with audio data instead of traditional tabular datasets.

---

## Future Improvements

Some improvements I would like to explore in future versions include:

* Real-time emotion detection using microphone input
* Deep learning models such as CNNs and LSTMs
* A web interface for easier interaction
* Better handling of noisy audio samples
* Support for additional speech datasets

---

## Technologies Used

* Python
* NumPy
* Pandas
* Librosa
* Scikit-Learn
* Matplotlib
* Seaborn
* Jupyter Notebook
* Git
* GitHub

---
