# XP Deep Learning Challenge — Cats vs Dogs

This notebook was developed as part of the **Machine Learning Architect Bootcamp** at **XP Educação**.

It explores **Convolutional Neural Networks (CNNs)** such as **VGG16**, **VGG19**, and **ResNet152**, applied to the *Cats vs Dogs (filtered)* dataset to understand:

- The number of **trainable parameters** in each architecture;  
- The impact of using `Flatten` vs. `GlobalAveragePooling2D`;  
- How dense layers increase model complexity;  
- The full pipeline of **preprocessing**, **data augmentation**, **train/test split**, and **normalization**.

---

## Notebook Structure

| Step | Description |
|:------|:-------------|
| **1️⃣ Dataset Download** | Downloaded via `tf.keras.utils.get_file()` (*cats_and_dogs_filtered.zip*) |
| **2️⃣ Preprocessing** | Resizing images to 220×128, loading with OpenCV, normalizing pixels (÷255) |
| **3️⃣ Data Augmentation** | Rotation (±45°), zoom variation (0.8–1.2×), width/height shifts (±20%) |
| **4️⃣ Data Split** | 70/30 train-test split using `train_test_split` |
| **5️⃣ Model Building** | Implementation of VGG16, VGG19, and ResNet152 (XP challenge standard) |
| **6️⃣ Parameter Counting** | Trainable parameter count using `tf.size(w).numpy()` |
| **7️⃣ Training** | Model training with the `fit()` method and metric evaluation |

---

## Key Results

| Model | Weighted Layers | Trainable Parameters (XP standard) | Observation |
|:-------|:----------------|:-----------------------------------|:-------------|
| **VGG16** | 16 | 81,839,938 | Flatten → Dense(4096) → Dense(4096) → Dense(2) |
| **VGG19** | 19 | 87,149,634 | Flatten → Dense(4096) → Dense(4096) → Dense(2) |
| **ResNet152** | 152 | 309,894,146 | Flatten → Dense(4096) → Dense(4096) → Dense(2) — deepest network studied |

---

## Technologies Used

- **Python 3.10+**
- **TensorFlow / Keras**
- **NumPy**
- **OpenCV**
- **scikit-learn**

---

## Credits

**Author:** Ludmila A. Lucas de Carvalho  
**Program:** Postgraduate in Artificial Intelligence — XP Educação  
**Module:** Machine Learning Architect Bootcamp  
**Institution:** [XP Educação](https://www.xpeducacao.com.br/)

---
## Notes

- The project follows the **XP standard architecture**:  
  `include_top=False`, `input_shape=(128, 220, 3)`,  
  `Flatten → Dense(4096) → Dense(4096) → Dense(2, softmax)`
- Dataset source: [*cats_and_dogs_filtered.zip*](https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip)

---
