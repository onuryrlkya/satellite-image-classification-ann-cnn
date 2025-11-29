# Satellite Image Classification: Comparative ANN vs. CNN Performance Analysis

## 🌟 Project Overview (English)

This project presents a deep learning-based comparative analysis for classifying satellite images into four distinct land cover classes: **Cloudy**, **Desert**, **Green Area**, and **Water**. The primary goal is to empirically and mathematically compare the performance of a basic **Artificial Neural Network (ANN)**, which processes flattened pixel data, against a **Convolutional Neural Network (CNN)**, which effectively utilizes the spatial hierarchy of the image data.

The project is structured within a Jupyter Notebook (`OnurYerlikaya220205066.ipynb`) and includes:

* **Data Preprocessing:** Image normalization to handle pixel values (0-255).
* **Model Architectures:** Implementation and training of simple ANN and CNN models.
* **Comparative Analysis:** Visualization of Accuracy/Loss curves across 15 epochs.
* **Performance Metrics:** Detailed Confusion Matrix and Classification Report (Precision, Recall, F1-Score) for the superior CNN model.

### 🚀 Key Findings

The experimental results confirmed the architectural superiority of CNN for image classification tasks:

* **CNN Accuracy:** Achieved a validation accuracy of **~95.4%**.
* **ANN Accuracy:** Plateaued at a validation accuracy of **~90.7%**.
* The CNN's ability to preserve and extract spatial features (edges, textures) resulted in a significantly better performance compared to the ANN's reliance on flattened, pixel-based features, which led to information loss.
* The primary misclassification challenge was observed between the **'Water'** and **'Green Area'** classes, likely due to spectral similarity (shallow water appearing dark green).

### 🛠️ Technology Stack

* **Language:** Python
* **Libraries:** TensorFlow/Keras, NumPy, Matplotlib, Scikit-learn (sklearn), Seaborn
* **Data:** Satellite Image Classification Dataset (4-class) from Kaggle.

### 📋 Setup and Installation

This project is designed to run in a Google Colab environment due to its reliance on GPU access for training.

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/YourUsername/satellite-image-classification-ann-cnn.git](https://github.com/YourUsername/satellite-image-classification-ann-cnn.git)
    cd satellite-image-classification-ann-cnn
    ```
2.  **Open the Notebook:** Upload the `OnurYerlikaya220205066.ipynb` file to Google Colab.
3.  **Mount Google Drive:** The notebook requires access to a pre-defined Google Drive path where the data and saved models reside.
    * **Required Path:** `/content/drive/MyDrive/DerinOgrenmeProje/data`
    * **Note:** If you don't have the original dataset, you must first create this structure and place the 4-class image data inside the `/data` folder, or modify the `BASE_DIR` variable in the notebook accordingly.
4.  **Run Cells:** Execute the notebook cells sequentially to mount the drive, load data, define models, train/load models, and generate the final analysis (plots and reports).

---

## 🇹🇷 Proje Özeti (Türkçe)

Bu proje, uydu görüntülerini dört farklı arazi örtüsü sınıfına (**Bulutlu**, **Çöl**, **Yeşil Alan** ve **Su**) ayırmak için derin öğrenme tabanlı karşılaştırmalı bir analiz sunmaktadır. Temel amaç, düzleştirilmiş piksel verilerini işleyen temel bir **Yapay Sinir Ağı (ANN)** ile görüntü verisinin mekansal hiyerarşisini etkin bir şekilde kullanan bir **Evrişimli Sinir Ağı (CNN)** arasındaki performans farkını deneysel ve matematiksel olarak kıyaslamaktır.

Proje, bir Jupyter Not Defteri (`OnurYerlikaya220205066.ipynb`) içinde yapılandırılmıştır ve şunları içerir:

* **Veri Ön İşleme:** Piksel değerlerinin (0-255) normalizasyonu.
* **Model Mimarileri:** Basit ANN ve CNN modellerinin implementasyonu ve eğitimi.
* **Karşılaştırmalı Analiz:** 15 epoch boyunca Doğruluk/Kayıp eğrilerinin görselleştirilmesi.
* **Performans Metrikleri:** Üstün performans gösteren CNN modeli için detaylı Karmaşıklık Matrisi ve Sınıflandırma Raporu (Precision, Recall, F1-Score).

### 🚀 Temel Bulgular

Deneysel sonuçlar, görüntü sınıflandırma görevlerinde CNN'in mimari üstünlüğünü doğrulamıştır:

* **CNN Doğruluğu:** **~%95.4** doğrulama doğruluğuna ulaşmıştır.
* **ANN Doğruluğu:** **~%90.7** doğrulama doğruluğunda plato çizmiştir.
* CNN'in mekansal öznitelikleri (kenarlar, dokular) koruma ve çıkarma yeteneği, bilgi kaybına yol açan ANN'in düzleştirilmiş piksel tabanlı özelliklerine kıyasla belirgin ölçüde daha iyi bir performans sağlamıştır.
* En temel yanlış sınıflandırma sorununun, spektral benzerlik nedeniyle (**'Su'** ve **'Yeşil Alan'**) sınıfları arasında olduğu gözlemlenmiştir.

### 🛠️ Kullanılan Teknolojiler

* **Dil:** Python
* **Kütüphaneler:** TensorFlow/Keras, NumPy, Matplotlib, Scikit-learn (sklearn), Seaborn
* **Veri:** Kaggle'dan elde edilen Uydu Görüntüsü Sınıflandırma Veri Seti (4 sınıf).

### 📋 Kurulum ve Kullanım

Bu proje, eğitim için GPU erişimine dayandığı için Google Colab ortamında çalıştırılmak üzere tasarlanmıştır.

1.  **Depoyu Klonlayın:**
    ```bash
    git clone [https://github.com/YourUsername/satellite-image-classification-ann-cnn.git](https://github.com/YourUsername/satellite-image-classification-ann-cnn.git)
    cd satellite-image-classification-ann-cnn
    ```
2.  **Not Defterini Açın:** `OnurYerlikaya220205066.ipynb` dosyasını Google Colab'a yükleyin.
3.  **Google Drive'ı Bağlayın:** Not defteri, veri ve kaydedilmiş modellerin bulunduğu önceden tanımlanmış bir Google Drive yoluna erişim gerektirir.
    * **Gerekli Yol:** `/content/drive/MyDrive/DerinOgrenmeProje/data`
    * **Not:** Eğer orijinal veri setine sahip değilseniz, bu yapıyı oluşturmalı ve 4 sınıflı görüntü verilerini `/data` klasörünün içine yerleştirmeli veya not defterindeki `BASE_DIR` değişkenini buna göre değiştirmelisiniz.
4.  **Hücreleri Çalıştırın:** Not defteri hücrelerini sırayla çalıştırarak Drive'ı bağlayın, verileri yükleyin, modelleri tanımlayın, eğitin/yükleyin ve son analizleri (grafikler ve raporlar) oluşturun.
