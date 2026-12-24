# Breast Cancer Prediction with an Artificial Neural Network

An end to end machine learning project that predicts whether a breast mass is malignant or benign from measurements taken from a digitized fine needle aspirate image. The main model is an artificial neural network built with the scikit-learn MLP classifier, benchmarked against logistic regression, random forest and a support vector machine on the same held out test split.

Built by Abdalmahmoud Adil Alnoor Suliman, Data Analyst and MSc in Data Science, based in Riyadh.

## Honest data notes

- The data is real and public. It is the Wisconsin Diagnostic Breast Cancer dataset from the UCI Machine Learning Repository, collected at the University of Wisconsin Hospitals in Madison, and loaded here through the breast cancer dataset loader that ships with scikit-learn. Nothing in this project is synthetic.
- The dataset has 569 samples and 30 numeric features. The features describe cell nuclei in the aspirate image, for example mean radius, mean texture, mean perimeter, mean area, smoothness, compactness, concavity and symmetry, each reported as a mean, a standard error and a worst value.
- The target has two classes: 212 malignant samples and 357 benign samples.
- This is an educational portfolio project, not a medical device. It must never be used for diagnosis or treatment decisions. Real clinical use would need external validation on current patient data, calibration, fairness checks and regulatory review.

## Method

1. Stratified split into 455 training samples and 114 test samples, keeping the malignant and benign ratio the same in both parts. The seed is fixed at 42 so every run reproduces the same split.
2. Feature scaling is fitted inside each model pipeline on the training split only, so no information from the test split leaks into training.
3. The ANN has two hidden layers with 32 and 16 units, ReLU activations, the Adam solver, a learning rate of 0.005 and early stopping on an internal validation split. It stopped after 17 epochs. This configuration was chosen by 5-fold cross validation on the training split, where it reached a mean accuracy of 96.9 percent, and the test split was not used for that choice.
4. Three baselines train on the exact same split for a fair comparison: logistic regression, a random forest with 300 trees and a support vector machine with an RBF kernel.

## Results

Precision, recall and F1 below treat benign as the positive class, which is the label convention of the dataset. The confusion matrix gives the malignant side directly.

| Model | Train accuracy | Test accuracy | Test precision | Test recall | Test F1 | Test ROC AUC |
| --- | --- | --- | --- | --- | --- | --- |
| ANN (MLP 32-16) | 0.985 | 0.982 | 0.986 | 0.986 | 0.986 | 0.996 |
| Logistic Regression | 0.989 | 0.982 | 0.986 | 0.986 | 0.986 | 0.995 |
| Random Forest | 1.000 | 0.947 | 0.958 | 0.958 | 0.958 | 0.994 |
| Support Vector Machine | 0.982 | 0.982 | 0.986 | 0.986 | 0.986 | 0.995 |

Reading the results honestly:

- The ANN classified 112 of the 114 test samples correctly. It caught 41 of the 42 malignant cases and 71 of the 72 benign cases, so it made one error of each kind.
- The ANN ties logistic regression and the support vector machine on test accuracy and has the highest ROC AUC by a small margin. On a test set this small, two errors separate 98.2 percent from 96.5 percent, so the honest claim is that the ANN matches strong classical baselines on this dataset, not that it beats them.
- The random forest reaches 100 percent on the training split and drops to 94.7 percent on the test split, a clear sign of overfitting that the regularized ANN avoids.

![ANN confusion matrix](confusion-matrix.png)

Full train and test metrics for every model, plus the feature list, are saved in [assets/metrics.json](assets/metrics.json) each time training runs.

## Run it

You need Python 3.10 or newer.

```bash
pip install -r requirements.txt
python train.py
python predict.py
pytest -q
```

- `python train.py` trains all four models, prints train and test metrics, saves the four charts and the metrics file into the assets folder, and saves the fitted ANN pipeline into the models folder.
- `python predict.py` runs inference on two real samples from the dataset, one malignant and one benign, and prints the predicted label with class probabilities.
- `python predict.py --features "17.99,10.38,122.8,..."` predicts one sample from 30 comma separated feature values in the dataset feature order listed in the metrics file.
- `python predict.py --csv samples.csv` predicts every row of a CSV file with 30 numeric columns. A header row is detected and skipped.
- `pytest -q` runs the test suite, 7 tests covering the dataset shape and class counts, the stratified split, ANN learning quality, probability output and input validation.

## Project structure

```text
src/data.py        dataset loading and the stratified split
src/model.py       ANN and baseline model definitions
src/evaluate.py    shared metric and ROC helpers
train.py           training, evaluation, charts and metrics export
predict.py         inference command line tool
tests/             pytest test suite
assets/            charts and the metrics file
models/            the fitted ANN pipeline after training
requirements.txt   Python dependencies
LICENSE            MIT license
```

## Limitations and next steps

- The dataset is small and decades old, so the scores describe this benchmark rather than performance on modern clinical data.
- The decision threshold is the default 0.5. In a screening setting, missing a malignant case costs far more than a false alarm, so a real system would tune the threshold for malignant recall and report that trade off explicitly.
- Useful extensions include probability calibration, repeated cross validation with confidence intervals, feature importance analysis and a small web demo for the inference script.

## License

Released under the MIT License. See the LICENSE file for details. The dataset itself belongs to its original creators at the University of Wisconsin and is distributed through the UCI Machine Learning Repository and scikit-learn.

## Portfolio

Project page: [Breast Cancer Prediction ANN by Abdalmahmoud Adil Alnoor Suliman](https://abdalmahmoud-adil.pages.dev/en/projects/breast-cancer-prediction-ann/) · [Arabic project page](https://abdalmahmoud-adil.pages.dev/ar/projects/breast-cancer-prediction-ann/) · [Portfolio](https://abdalmahmoud-adil.pages.dev/en/)
