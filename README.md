# Mental Health Text Classification using Deep Neural Network

## Overview

This project implements a **multi-class text classification model** using Natural Language Processing (NLP) and Deep Learning.

The objective is to classify textual statements into one of seven categories based on their textual content. The project uses **TF-IDF (Term Frequency–Inverse Document Frequency)** for text vectorization and a **Feed-Forward Deep Neural Network (DNN)** built with TensorFlow and Keras for classification.

The model also supports predictions on custom user-provided text.

## Classification Categories

The model classifies statements into the following seven categories:

1. Anxiety
2. Bipolar
3. Depression
4. Normal
5. Personality disorder
6. Stress
7. Suicidal

## Dataset

The project uses the Mental Health Dataset available on Kaggle:

- Dataset: [Mental Health Dataset](https://www.kaggle.com/datasets/safaalaishamif/mental-health-dataset)
- Input feature: `statement`
- Target variable: `status`

The dataset contains textual statements and their corresponding categories.

After removing missing values, the notebook works with approximately **52,681 records**.

### Data Preprocessing

The following preprocessing steps are performed:

- Load the CSV dataset using Pandas.
- Remove the unnecessary `Unnamed: 0` column.
- Inspect dataset structure, data types, and descriptive statistics.
- Remove records containing missing values.
- Examine class distribution and class percentages.
- Separate input statements (`X`) and target labels (`y`).

## Methodology

### 1. Train, Validation and Test Split

The dataset is divided into three subsets using Scikit-learn's `train_test_split`.

| Dataset | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

Stratified splitting is used to preserve the approximate distribution of the seven target classes across the three subsets.

A fixed random state (`random_state=42`) is used for reproducibility.

### 2. Text Vectorization using TF-IDF

The Keras `Tokenizer` is used to build a vocabulary from the training statements.

```python
tokenizer = Tokenizer(oov_token="<UNK>")

tokenizer.fit_on_texts(X_train)
```

The statements are transformed into numerical feature vectors using:

```python
tokenizer.texts_to_matrix(texts, mode="tfidf")
```

TF-IDF assigns numerical weights to words based on their importance in the documents.

The vocabulary is fitted only on the training data. The same tokenizer is subsequently used to transform validation and test data.

### 3. Target Label Encoding

The seven categorical target labels are converted into numerical representations using Scikit-learn's `LabelEncoder`.

The encoded labels are then converted into one-hot vectors using Keras `to_categorical()`.

This allows the model to learn a seven-class classification problem.

## Deep Neural Network Architecture

A Feed-Forward Deep Neural Network is implemented using the Keras Functional API.

### Architecture

| Layer | Configuration |
|---|---|
| Input | TF-IDF feature vector |
| Dense Layer 1 | 128 neurons, ReLU |
| Dropout 1 | 0.4 |
| Dense Layer 2 | 64 neurons, ReLU |
| Dropout 2 | 0.3 |
| Output Layer | 7 neurons, Softmax |

The model contains approximately **6.66 million trainable parameters** for the vocabulary size used in the notebook.

### Output Layer

The final layer uses the Softmax activation function to produce a probability distribution across the seven categories.

The predicted category is selected using the class with the highest predicted probability.

### Model Compilation

The model is compiled using:

- Optimizer: Adam
- Loss Function: Categorical Crossentropy
- Metrics: Categorical Accuracy, Precision, Recall and F1 Score

### Model Training

The model is trained using:

- Epochs: 10 (maximum)
- Batch Size: 32
- Validation Data: 15% of the dataset
- Early Stopping: Monitors validation loss
- Patience: 4 epochs
- Restore Best Weights: Enabled

Early stopping helps prevent unnecessary training when validation loss stops improving.

## Model Evaluation

The trained model is evaluated on the training, validation and test datasets.

The notebook uses the following evaluation techniques:

- Accuracy
- Precision
- Recall
- F1 Score
- Classification Report
- Confusion Matrix

Scikit-learn's `classification_report` is used to obtain class-wise precision, recall, F1 score, macro average and weighted average.

### Test Results

The following results were obtained in the recorded notebook execution:

| Metric | Test Score |
|---|---:|
| Accuracy | 79.21% |
| Macro Precision | 78.09% |
| Macro Recall | 73.37% |
| Macro F1 Score | 75.28% |
| Weighted Precision | 79.29% |
| Weighted Recall | 79.21% |
| Weighted F1 Score | 79.03% |

These results represent one execution of the notebook and may vary with changes to the dataset, preprocessing, or model configuration.

### Class-wise Test Performance

| Class | Precision | Recall | F1 Score |
|---|---:|---:|---:|
| Anxiety | 84.86% | 78.82% | 81.73% |
| Bipolar | 84.30% | 79.86% | 82.02% |
| Depression | 74.55% | 71.09% | 72.78% |
| Normal | 91.49% | 94.70% | 93.07% |
| Personality disorder | 73.43% | 65.22% | 69.08% |
| Stress | 71.43% | 47.68% | 57.19% |
| Suicidal | 66.59% | 76.22% | 71.08% |

## Visualization

The notebook includes visualizations for:

1. Class distribution and class percentages.
2. Training and validation loss.
3. Training and validation accuracy.
4. Training and validation precision and recall.
5. Confusion matrix for test predictions.

These visualizations help examine class imbalance, training behaviour, generalization and class-wise prediction errors.

## Custom Text Prediction

The trained model can also classify custom statements.

The prediction pipeline consists of:

1. Accepting a custom text statement.
2. Transforming the statement using the already-fitted TF-IDF tokenizer.
3. Passing the vectorized representation to the trained neural network.
4. Obtaining Softmax probabilities for all seven categories.
5. Selecting the category with the highest predicted probability.

Example:

```python
custom_text = [
    "I feel very stressed and worried about my future."
]

custom_vector = tokenizer.texts_to_matrix(
    custom_text,
    mode="tfidf"
)

prediction_prob = model.predict(custom_vector)

predicted_class = np.argmax(
    prediction_prob,
    axis=1
)[0]

predicted_label = encoder.inverse_transform(
    [predicted_class]
)[0]

print("Predicted Class:", predicted_label)
```

## Technologies and Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- TensorFlow
- Keras
- Scikit-learn
- Natural Language Processing
- TF-IDF
- Deep Learning
- Multi-class Classification

## Key Concepts Demonstrated

- Text preprocessing and data exploration
- Vocabulary construction using Keras Tokenizer
- TF-IDF text representation
- Label encoding and one-hot encoding
- Feed-Forward Neural Networks
- ReLU and Softmax activation functions
- Dropout regularization
- Categorical Crossentropy
- Model training and validation
- Early stopping
- Multi-class model evaluation
- Confusion matrix and classification report
- Custom text inference

## Limitations and Responsible Use

This project is an educational machine-learning experiment for text classification.

The predicted categories should **not** be interpreted as medical diagnoses, clinical assessments, or reliable suicide-risk evaluations.

Text classification models can make incorrect predictions, and their output probabilities are not necessarily calibrated confidence scores. Mental-health decisions should always involve qualified professionals and appropriate support.

## Conclusion

This project demonstrates an end-to-end NLP and Deep Learning workflow, starting from raw textual data and ending with multi-class predictions on custom text.

It combines TF-IDF feature extraction with a Feed-Forward Deep Neural Network and demonstrates model training, validation, evaluation, visualization and inference.
