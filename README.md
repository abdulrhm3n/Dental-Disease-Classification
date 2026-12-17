# Dental-Disease-Classification
# 🦷 Dental Disease Classification Using Deep Learning

## 📌 Project Overview

Dental Disease Classification is a deep learning project that aims to classify dental abnormalities from panoramic dental X-ray image crops using Convolutional Neural Networks (CNNs) and Transfer Learning.

The project uses the PanoraDent dataset and compares three deep learning models to identify the best-performing model based on multiple evaluation metrics.

A web-based application built with Streamlit allows users to upload dental image crops and receive classification predictions.

## 🎯 Project Objectives

- Explore and analyze the dental X-ray dataset.
- Prepare and preprocess annotated dental image crops.
- Train and compare multiple deep learning models.
- Evaluate model performance using classification metrics.
- Develop a user-friendly web application for image classification.

## 📂 Dataset

The project uses the PanoraDent dataset, containing panoramic dental radiographs and bounding-box annotations.

The classification task focuses on seven target classes:

1. Dental Caries
2. Endodontically Treated Tooth
3. Impacted Third Molar
4. Missing Tooth
5. Periapical Lesion
6. Retained Root
7. Tooth Fracture

### Dataset Split

| Split | Original Images |
|---|---:|
| Training | 915 |
| Validation | 191 |
| Testing | 189 |

A total of 7,946 valid image crops were generated for the seven target classes.

## ⚙️ Methodology

The project workflow consists of:

1. Dataset Collection
2. Exploratory Data Analysis (EDA)
3. Image-Level Data Splitting
4. Target Class Selection
5. Bounding-Box Crop Extraction
6. Image Preprocessing and Resizing
7. Deep Learning Model Training
8. Model Evaluation and Comparison
9. Final Model Selection
10. Streamlit GUI Development

### Image Preprocessing

- Convert images to RGB.
- Preserve the original aspect ratio.
- Resize images to 224 × 224 pixels.
- Apply centered black padding.
- Apply MobileNetV2 preprocessing.

## 🧠 Models

Three models were trained and evaluated:

- Baseline CNN
- MobileNetV2
- Weighted MobileNetV2

The weighted MobileNetV2 model was selected as the final model because it achieved the best Balanced Accuracy and Macro F1-score.

## 📊 Experimental Results

| Model | Accuracy | Balanced Accuracy | Macro F1 |
|---|---:|---:|---:|
| Baseline CNN | 87.24% | 66.96% | 68.05% |
| MobileNetV2 | 89.97% | 68.54% | 71.15% |
| Weighted MobileNetV2 | 89.24% | 71.79% | 73.20% |

### Final Model

**Weighted MobileNetV2**

- Accuracy: 89.24%
- Balanced Accuracy: 71.79%
- Macro F1-score: 73.20%

## 🌐 Live Demo

Try the deployed Streamlit application:

### [🦷 Open Dental AI Classifier](https://dental-ai-classifier.streamlit.app/)

The application allows users to:

- Upload a dental X-ray image crop.
- View the uploaded image.
- Predict one of seven dental disease classes.
- View the predicted class and confidence score.
- Explore probabilities for all seven classes.

## 💻 Installation and Usage

### Requirements

- Python
- TensorFlow
- NumPy
- Pillow
- Streamlit

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Web Application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## 📁 Project Structure

```text
Dental-Disease-Classification/
│
├── app.py
├── predict.py
├── requirements.txt
├── README.md
│
└── models/
    └── final_dental_model.keras
```

## ⚠️ Limitations

- The model classifies pre-extracted dental image crops; it does not automatically detect abnormalities in a complete panoramic X-ray.
- Patient-level independence cannot be guaranteed because patient identifiers were not retained in the available split information.
- Some classes have limited testing samples, which affects evaluation reliability.
- The dataset annotations have not been independently validated by dental specialists.

**Important:** This project is intended for educational and research purposes only. It is not a medical diagnostic tool and must not be used as a substitute for professional dental examination.

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pillow
- Streamlit
- MobileNetV2
- Google Colab

## 📚 Resources

- PanoraDent Dataset
- TensorFlow Documentation: https://www.tensorflow.org/
- Streamlit Documentation: https://docs.streamlit.io/
- MobileNetV2: https://arxiv.org/abs/1801.04381

---

**Dental Disease Classification — Deep Learning Project**
