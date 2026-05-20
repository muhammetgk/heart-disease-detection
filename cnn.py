#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Kalp Hastalığı Tespiti CNN Modeli
=================================

Bu kod, UCI Heart Disease veri setini kullanarak kardiyoloji alanında
kalp hastalığı teşhisi için CNN tabanlı bir derin öğrenme modeli oluşturur.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold

# Derin öğrenme için gerekli kütüphaneler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, Flatten, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

# Uyarıları gizle
import warnings
warnings.filterwarnings('ignore')

# Rastgele sayı üretimi için seed
np.random.seed(42)
tf.random.set_seed(42)

# Veri setini yükle
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
column_names = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 
    'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
]

# Veriyi oku ve temizle
df = pd.read_csv(url, names=column_names, na_values='?')
df = df.dropna()  # Eksik değerleri içeren satırları kaldır

# Hedef değişkeni iki sınıfa dönüştür (0: Kalp hastalığı yok, 1: Kalp hastalığı var)
df['target'] = df['target'].apply(lambda x: 0 if x == 0 else 1)

# Veri setinin genel bilgilerini yazdır
print("Veri Seti Boyutu:", df.shape)
print("\nVeri Seti Bilgileri:")
print(df.info())
print("\nVeri İstatistikleri:")
print(df.describe())

# Veri korelasyonunu görselleştir
plt.figure(figsize=(14, 10))
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title('Veri Seti Korelasyon Matrisi', fontsize=16)
plt.tight_layout()
plt.savefig('korelasyon_matrisi.png')
plt.close()

# Sınıf dağılımını görselleştir
plt.figure(figsize=(10, 6))
sns.countplot(x='target', data=df, palette='Set2')
plt.title('Sınıf Dağılımı', fontsize=16)
plt.xlabel('Kalp Hastalığı (0: Yok, 1: Var)', fontsize=14)
plt.ylabel('Hasta Sayısı', fontsize=14)
plt.tight_layout()
plt.savefig('sinif_dagilimi.png')
plt.close()

# Özellikler ve hedef değişkeni ayır
X = df.drop('target', axis=1)
y = df['target']

# Veriyi eğitim ve test olarak ayır
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Veriyi standardize et
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# CNN modeli için veriyi yeniden şekillendir
X_train_cnn = X_train_scaled.reshape(X_train_scaled.shape[0], X_train_scaled.shape[1], 1)
X_test_cnn = X_test_scaled.reshape(X_test_scaled.shape[0], X_test_scaled.shape[1], 1)

# Etiketleri one-hot encoding formatına dönüştür
y_train_categorical = to_categorical(y_train, 2)
y_test_categorical = to_categorical(y_test, 2)

# ---------------------------------------------------------------------------
# CNN Modelini Tanımla
# ---------------------------------------------------------------------------

def create_cnn_model(filters=64, kernel_size=3, dropout_rate=0.3, learning_rate=0.001):
    """
    1-Boyutlu CNN modelini oluşturur.
    
    Parametreler:
    filters (int): Konvolüsyon katmanlarındaki filtre sayısı
    kernel_size (int): Konvolüsyon çekirdeğinin boyutu
    dropout_rate (float): Dropout oranı
    learning_rate (float): Öğrenme oranı
    
    Returns:
    model: Oluşturulan CNN modeli
    """
    model = Sequential([
        # İlk konvolüsyon bloğu
        Conv1D(filters=filters, kernel_size=kernel_size, activation='relu', 
               input_shape=(X_train_cnn.shape[1], 1), padding='same'),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(dropout_rate),
        
        # İkinci konvolüsyon bloğu
        Conv1D(filters=filters*2, kernel_size=kernel_size, activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(dropout_rate),
        
        # Düzleştirme ve tam bağlantılı katmanlar
        Flatten(),
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(dropout_rate),
        Dense(32, activation='relu'),
        BatchNormalization(),
        Dropout(dropout_rate/2),
        Dense(2, activation='softmax')  # İki sınıflı sınıflandırma
    ])
    
    # Modeli derle
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer,
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

# ---------------------------------------------------------------------------
# Hiperparametre Arama ve Model Eğitimi
# ---------------------------------------------------------------------------

# Erken durma ve öğrenme oranı azaltma için callback fonksiyonları
early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, verbose=1, min_lr=0.00001)

# Hiperparametre kombinasyonları
param_grid = {
    'filters': [32, 64],
    'kernel_size': [3, 5],
    'dropout_rate': [0.3, 0.5],
    'learning_rate': [0.001, 0.0005]
}

# Sonuçları tutacak liste
cnn_results = []

# Tüm hiperparametre kombinasyonları için modeli eğit
for filters in param_grid['filters']:
    for kernel_size in param_grid['kernel_size']:
        for dropout_rate in param_grid['dropout_rate']:
            for learning_rate in param_grid['learning_rate']:
                print(f"\n=== CNN Model: filters={filters}, kernel_size={kernel_size}, dropout={dropout_rate}, lr={learning_rate} ===")
                
                # Modeli oluştur
                model = create_cnn_model(filters, kernel_size, dropout_rate, learning_rate)
                
                # Modeli eğit
                history = model.fit(
                    X_train_cnn, y_train_categorical,
                    epochs=100,
                    batch_size=16,
                    validation_split=0.2,
                    callbacks=[early_stopping, reduce_lr],
                    verbose=2
                )
                
                # Modeli değerlendir
                y_pred_prob = model.predict(X_test_cnn)
                y_pred = np.argmax(y_pred_prob, axis=1)
                accuracy = accuracy_score(y_test, y_pred)
                
                # Sonuçları kaydet
                result = {
                    'filters': filters,
                    'kernel_size': kernel_size,
                    'dropout_rate': dropout_rate,
                    'learning_rate': learning_rate,
                    'accuracy': accuracy,
                    'history': history,
                    'model': model
                }
                cnn_results.append(result)
                
                print(f"Test Accuracy: {accuracy:.4f}")

# En iyi CNN modelini bul
best_cnn = max(cnn_results, key=lambda x: x['accuracy'])
print(f"\nEn İyi CNN Modeli: filters={best_cnn['filters']}, kernel_size={best_cnn['kernel_size']}, "
      f"dropout={best_cnn['dropout_rate']}, lr={best_cnn['learning_rate']}, acc={best_cnn['accuracy']:.4f}")

# En iyi modeli kullanarak tahmin yap
best_model = best_cnn['model']
y_pred_prob = best_model.predict(X_test_cnn)
y_pred = np.argmax(y_pred_prob, axis=1)

# Performans metrikleri
print("\nCNN Modeli Sınıflandırma Raporu:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title('CNN Modeli Karışıklık Matrisi', fontsize=16)
plt.xlabel('Tahmin Edilen Sınıf', fontsize=14)
plt.ylabel('Gerçek Sınıf', fontsize=14)
plt.tight_layout()
plt.savefig('cnn_confusion_matrix.png')
plt.close()

# Eğitim sürecini görselleştir
history = best_cnn['history']
plt.figure(figsize=(12, 5))

# Doğruluk eğrisi
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Eğitim')
plt.plot(history.history['val_accuracy'], label='Doğrulama')
plt.title('Model Doğruluğu', fontsize=14)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Doğruluk', fontsize=12)
plt.legend()

# Kayıp eğrisi
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Eğitim')
plt.plot(history.history['val_loss'], label='Doğrulama')
plt.title('Model Kaybı', fontsize=14)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Kayıp', fontsize=12)
plt.legend()

plt.tight_layout()
plt.savefig('cnn_egitim_sureci.png')
plt.close()

# ---------------------------------------------------------------------------
# Alternatif Makine Öğrenmesi Modelleri
# ---------------------------------------------------------------------------

# 1. Random Forest
rf_model = RandomForestClassifier(random_state=42)
param_grid_rf = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5]
}

grid_rf = GridSearchCV(rf_model, param_grid_rf, cv=5, scoring='accuracy', verbose=1)
grid_rf.fit(X_train_scaled, y_train)

rf_best = grid_rf.best_estimator_
rf_pred = rf_best.predict(X_test_scaled)
rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nRandom Forest Sonuçları:")
print(f"En İyi Parametreler: {grid_rf.best_params_}")
print(f"Accuracy: {rf_accuracy:.4f}")
print("Sınıflandırma Raporu:")
print(classification_report(y_test, rf_pred))

# 2. SVM
svm_model = SVC(probability=True, random_state=42)
param_grid_svm = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto']
}

grid_svm = GridSearchCV(svm_model, param_grid_svm, cv=5, scoring='accuracy', verbose=1)
grid_svm.fit(X_train_scaled, y_train)

svm_best = grid_svm.best_estimator_
svm_pred = svm_best.predict(X_test_scaled)
svm_accuracy = accuracy_score(y_test, svm_pred)

print("\nSVM Sonuçları:")
print(f"En İyi Parametreler: {grid_svm.best_params_}")
print(f"Accuracy: {svm_accuracy:.4f}")
print("Sınıflandırma Raporu:")
print(classification_report(y_test, svm_pred))

# 3. KNN
knn_model = KNeighborsClassifier()
param_grid_knn = {
    'n_neighbors': [3, 5, 7, 9],
    'weights': ['uniform', 'distance'],
    'p': [1, 2]  # Manhattan veya Euclidean mesafe
}

grid_knn = GridSearchCV(knn_model, param_grid_knn, cv=5, scoring='accuracy', verbose=1)
grid_knn.fit(X_train_scaled, y_train)

knn_best = grid_knn.best_estimator_
knn_pred = knn_best.predict(X_test_scaled)
knn_accuracy = accuracy_score(y_test, knn_pred)

print("\nKNN Sonuçları:")
print(f"En İyi Parametreler: {grid_knn.best_params_}")
print(f"Accuracy: {knn_accuracy:.4f}")
print("Sınıflandırma Raporu:")
print(classification_report(y_test, knn_pred))

# ---------------------------------------------------------------------------
# Tüm Modellerin Karşılaştırması
# ---------------------------------------------------------------------------

# ROC Eğrisi için tahminler
cnn_probs = y_pred_prob[:, 1]
rf_probs = rf_best.predict_proba(X_test_scaled)[:, 1]
svm_probs = svm_best.predict_proba(X_test_scaled)[:, 1]
knn_probs = knn_best.predict_proba(X_test_scaled)[:, 1]

# ROC Eğrisi ve AUC hesaplama
fpr_cnn, tpr_cnn, _ = roc_curve(y_test, cnn_probs)
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_probs)
fpr_svm, tpr_svm, _ = roc_curve(y_test, svm_probs)
fpr_knn, tpr_knn, _ = roc_curve(y_test, knn_probs)

roc_auc_cnn = auc(fpr_cnn, tpr_cnn)
roc_auc_rf = auc(fpr_rf, tpr_rf)
roc_auc_svm = auc(fpr_svm, tpr_svm)
roc_auc_knn = auc(fpr_knn, tpr_knn)

# ROC Eğrilerini görselleştir
plt.figure(figsize=(10, 8))
plt.plot(fpr_cnn, tpr_cnn, color='blue', lw=2, label=f'CNN (AUC = {roc_auc_cnn:.3f})')
plt.plot(fpr_rf, tpr_rf, color='green', lw=2, label=f'Random Forest (AUC = {roc_auc_rf:.3f})')
plt.plot(fpr_svm, tpr_svm, color='red', lw=2, label=f'SVM (AUC = {roc_auc_svm:.3f})')
plt.plot(fpr_knn, tpr_knn, color='purple', lw=2, label=f'KNN (AUC = {roc_auc_knn:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Yanlış Pozitif Oranı', fontsize=14)
plt.ylabel('Doğru Pozitif Oranı', fontsize=14)
plt.title('Alıcı İşletim Karakteristiği (ROC) Eğrisi', fontsize=16)
plt.legend(loc="lower right", fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('roc_karsilastirma.png')
plt.close()

# Tüm modellerin doğruluk değerlerini karşılaştır
model_names = ['CNN', 'Random Forest', 'SVM', 'KNN']
accuracies = [best_cnn['accuracy'], rf_accuracy, svm_accuracy, knn_accuracy]

plt.figure(figsize=(10, 6))
colors = ['blue', 'green', 'red', 'purple']
bars = plt.bar(model_names, accuracies, color=colors)
plt.ylim([0.6, 1.0])  # Daha iyi görselleştirme için y eksenini sınırla
plt.title('Model Doğruluk Karşılaştırması', fontsize=16)
plt.ylabel('Doğruluk', fontsize=14)
plt.grid(axis='y', alpha=0.3)

# Çubukların üzerine değerleri yaz
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{acc:.4f}', ha='center', va='bottom', fontsize=12)

plt.tight_layout()
plt.savefig('model_karsilastirma.png')
plt.close()

# Sonuçları tablolaştır ve kaydet
results_df = pd.DataFrame({
    'Model': model_names,
    'Doğruluk': accuracies,
    'AUC': [roc_auc_cnn, roc_auc_rf, roc_auc_svm, roc_auc_knn]
})
print("\nTüm Modellerin Karşılaştırması:")
print(results_df.to_string(index=False))
results_df.to_csv('model_karsilastirma_sonuclari.csv', index=False)

print("\nKalp Hastalığı Tespiti için Derin Öğrenme ve Makine Öğrenmesi Analizi Tamamlandı!")