# Knee Radiograph Classification Using EfficientNetV2-S

## System Overview
This project explores deep learning for classifying knee radiographs into three categories: Normal, Osteopenia and Osteoporosis. It uses an ImageNet-pretrained EfficientNetV2-S architecture, fine-tuned with PyTorch for medical image classification.

The pipeline covers dataset preparation, transfer learning, class-imbalance handling, model checkpointing and evaluation on a held-out test set.
### 🔬 Clinical & Research Highlights
The project focuses on evaluating medical image classification beyond overall accuracy, with particular attention to class imbalance and differences in recognition performance across diagnostic categories.

* **Class-Imbalance Awareness:** Applied inverse-frequency class weighting during training to account for differences in the number of samples across categories. Class-wise recall was examined alongside aggregate metrics to identify categories where the model had difficulty recognizing actual cases.
* **Radiograph-Oriented Data Augmentation:** Used horizontal flipping, small translations and brightness adjustments during training. Validation and test images were processed without random augmentation to maintain consistent evaluation conditions.
* **Transparent Evaluation & Future Research:**  Evaluated the model using test accuracy, macro F1-score, class-wise recall and a confusion matrix. The results highlight differences in recognition performance, particularly for Osteoporosis, motivating further investigation into class-specific optimization, ordinal classification approaches and model generalization.

## My Core Engineering Contributions
* **Class Imbalance Mitigation:**  Implemented inverse-frequency class weighting using sklearn.utils.class_weight.compute_class_weight and weighted cross-entropy loss to account for class distribution differences in the training dataset.
* **Model Training and Checkpointing** Fine-tuned an ImageNet-pretrained EfficientNetV2-S model using Adam optimization, weight decay and StepLR learning-rate scheduling. Implemented checkpoint selection based on validation accuracy, with validation loss used as a tie-breaker.
* **Modular Evaluation Pipeline:** Separated training and evaluation functions into reusable components. Implemented metric reporting, classification reports, per-class recall calculations, confusion matrix generation and prediction visualizations. An additional Test-Time Augmentation (TTA) validation utility is implemented but was not used to produce the reported test results.

## Tech Stack
* **Framework:** PyTorch, Torchvision
* **Architecture:** EfficientNet-V2-S (Transfer Learning)
* **Data Processing:** Scikit-learn, NumPy, Pandas
* **Visualization:** Matplotlib
* **Data Pipeline:** Kagglehub, tqdm

## Model Evaluation & Performance
The best model checkpoint was selected using validation performance and subsequently evaluated on a separate held-out test set.

| Evaluation Metric | Result |
|:---|---:|
| Best Validation Accuracy | 78.06% |
| Best Validation Loss | 0.5565 |
| Test Accuracy | **80.19%** |
| Macro F1-Score | **0.8002** |

### Class-Wise Test Recall

| Class | Recall |
|:---|---:|
| Normal | 81.67% |
| Osteopenia | 88.89% |
| Osteoporosis | 70.00% |

The class-wise results show that recognition performance varies across categories, with Osteoporosis having the lowest recall. This illustrates why aggregate accuracy alone may not adequately describe the performance of a medical image classifier.

**Limitations**: This is an experimental classification project and has not undergone clinical validation or external evaluation across independent hospital datasets. Further work could investigate patient-level data separation, external validation, uncertainty estimation and approaches to improve minority-class recognition.

## Loss Curve
![Learning Curves](results/learning_curves.png)

## Prediction Samplea
![Prediction Samples](results/prediction_samples.png)

## Confsion Matrix
![Confusion Matrix](results/confusion_matrix.png)

## How to Run

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
2. **Download the Dataset:**
   ```bash
   import kagglehub
   kagglehub.dataset_download("fuyadhasanbhoyan/knee-osteoarthritis-classification-224224")
3. **Train the Model:**
   ``` bash
    python3 train.py
