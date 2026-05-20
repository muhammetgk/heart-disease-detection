#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Kalp Hastalığı Tespiti: Makine Öğrenmesi Karşılaştırma Analizi
===============================================================

Bu kod, kalp hastalığı tespiti için derin öğrenme modelini çeşitli
makine öğrenmesi algoritmaları ile karşılaştırır.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, 
                            roc_curve, auc, precision_recall_curve, average_precision_score)
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, Flatten, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
import warnings
warnings.filterwarnings('ignore')

# Veri setini yükle
def load_and_preprocess_data():
    """Veri setini yükler ve ön işleme yapar."""
    print("Veri seti yükleniyor ve ön işleniyor...")
    
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    column_names = [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 
        'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
    ]
    
    # Veri setini oku
    df = pd.read_csv(url, names=column_names, na_values='?')
    df = df.dropna()  # Eksik değerleri içeren satırları kaldır
    
    # Hedef değişkeni iki sınıfa dönüştür (0: Kalp hastalığı yok, 1: Kalp hastalığı var)
    df['target'] = df['target'].apply(lambda x: 0 if x == 0 else 1)
    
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
    
    print("Veri seti hazır!")
    print(f"Eğitim seti boyutu: {X_train.shape}")
    print(f"Test seti boyutu: {X_test.shape}")
    
    return (X_train, X_test, y_train, y_test, 
            X_train_scaled, X_test_scaled, 
            X_train_cnn, X_test_cnn, 
            y_train_categorical, y_test_categorical,
            df)

# CNN modelini oluştur
def create_cnn_model(input_shape, filters=64, kernel_size=3, dropout_rate=0.3, learning_rate=0.001):
    """CNN modelini oluşturur."""
    model = Sequential([
        # İlk konvolüsyon bloğu
        Conv1D(filters=filters, kernel_size=kernel_size, activation='relu', 
               input_shape=input_shape, padding='same'),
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
        Dense(2, activation='softmax')
    ])
    
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer,
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

# CNN modelini eğit
def train_cnn_model(X_train_cnn, y_train_categorical, X_test_cnn, y_test_categorical):
    """CNN modelini eğitir ve değerlendirir."""
    print("\nCNN modeli eğitiliyor...")
    
    # Model için input shape (Özellik sayısı, kanal sayısı)
    input_shape = (X_train_cnn.shape[1], 1)
    
    # Erken durma ve öğrenme oranı azaltma için callback fonksiyonları
    early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True, verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, verbose=1, min_lr=0.00001)
    
    # En iyi parametreler
    best_params = {'filters': 64, 'kernel_size': 3, 'dropout_rate': 0.3, 'learning_rate': 0.001}
    
    # Modeli oluştur
    model = create_cnn_model(
        input_shape, 
        filters=best_params['filters'], 
        kernel_size=best_params['kernel_size'], 
        dropout_rate=best_params['dropout_rate'], 
        learning_rate=best_params['learning_rate']
    )
    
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
    y_test = np.argmax(y_test_categorical, axis=1)
    
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"CNN Model Performansı:")
    print(f"Doğruluk: {accuracy:.4f}")
    print(classification_report(y_test, y_pred))
    
    return model, y_pred, y_pred_prob, history, best_params

# Makine öğrenmesi modellerini değerlendir
def evaluate_ml_models(X_train_scaled, y_train, X_test_scaled, y_test):
    """Çeşitli makine öğrenmesi modellerini değerlendirir."""
    print("\nMakine öğrenmesi modelleri değerlendiriliyor...")
    
    # Modeller ve parametreleri
    models = {
        'Random Forest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {
                'n_estimators': [100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5]
            }
        },
        'SVM': {
            'model': SVC(probability=True, random_state=42),
            'params': {
                'C': [0.1, 1, 10],
                'kernel': ['linear', 'rbf'],
                'gamma': ['scale', 'auto']
            }
        },
        'KNN': {
            'model': KNeighborsClassifier(),
            'params': {
                'n_neighbors': [3, 5, 7, 9],
                'weights': ['uniform', 'distance'],
                'p': [1, 2]
            }
        },
        'Logistic Regression': {
            'model': LogisticRegression(random_state=42, max_iter=1000),
            'params': {
                'C': [0.1, 1, 10, 100],
                'solver': ['liblinear', 'lbfgs'],
                'penalty': ['l1', 'l2']
            }
        },
        'Decision Tree': {
            'model': DecisionTreeClassifier(random_state=42),
            'params': {
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'criterion': ['gini', 'entropy']
            }
        },
        'LDA': {
            'model': LinearDiscriminantAnalysis(),
            'params': {
                'solver': ['svd', 'lsqr'],
                'shrinkage': [None, 'auto']
            }
        }
    }
    
    # Sonuçları tutacak liste
    results = {}
    
    # Her modeli değerlendir
    for name, config in models.items():
        print(f"\nModel: {name}")
        model = config['model']
        params = config['params']
        
        # Grid Search ile en iyi parametreleri bul
        grid_search = GridSearchCV(model, params, cv=5, scoring='accuracy', verbose=1)
        grid_search.fit(X_train_scaled, y_train)
        
        best_model = grid_search.best_estimator_
        y_pred = best_model.predict(X_test_scaled)
        y_pred_prob = best_model.predict_proba(X_test_scaled)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"En İyi Parametreler: {grid_search.best_params_}")
        print(f"Doğruluk: {accuracy:.4f}")
        print(classification_report(y_test, y_pred))
        
        # Sonuçları kaydet
        results[name] = {
            'model': best_model,
            'accuracy': accuracy,
            'y_pred': y_pred,
            'y_pred_prob': y_pred_prob,
            'best_params': grid_search.best_params_
        }
    
    return results

# Model karşılaştırması görselleştirme
def visualize_comparisons(y_test, cnn_results, ml_results, df):
    """Model performanslarını karşılaştır ve görselleştir."""
    print("\nModel karşılaştırmaları görselleştiriliyor...")
    
    # ROC Eğrisi için hazırlık
    plt.figure(figsize=(12, 10))
    
    # CNN ROC
    fpr_cnn, tpr_cnn, _ = roc_curve(y_test, cnn_results['y_pred_prob'][:, 1])
    roc_auc_cnn = auc(fpr_cnn, tpr_cnn)
    plt.plot(fpr_cnn, tpr_cnn, color='blue', lw=2, label=f'CNN (AUC = {roc_auc_cnn:.3f})')
    
    # Diğer modeller için ROC
    colors = ['green', 'red', 'purple', 'orange', 'brown', 'pink']
    
    for i, (name, results) in enumerate(ml_results.items()):
        fpr, tpr, _ = roc_curve(y_test, results['y_pred_prob'])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=colors[i], lw=2, label=f'{name} (AUC = {roc_auc:.3f})')
    
    # ROC grafiği ayarları
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Yanlış Pozitif Oranı', fontsize=14)
    plt.ylabel('Doğru Pozitif Oranı', fontsize=14)
    plt.title('Alıcı İşletim Karakteristiği (ROC) Eğrileri', fontsize=16)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.savefig('roc_karsilastirma.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Doğruluk karşılaştırması
    model_names = ['CNN'] + list(ml_results.keys())
    accuracies = [cnn_results['accuracy']] + [results['accuracy'] for name, results in ml_results.items()]
    
    plt.figure(figsize=(12, 8))
    colors = ['blue'] + colors[:len(ml_results)]
    bars = plt.bar(model_names, accuracies, color=colors)
    plt.ylim([0.7, 1.0])  # Daha iyi görselleştirme için y eksenini sınırla
    plt.title('Model Doğruluk Karşılaştırması', fontsize=16)
    plt.ylabel('Doğruluk', fontsize=14)
    plt.grid(axis='y', alpha=0.3)
    
    # Çubukların üzerine değerleri yaz
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{acc:.4f}', ha='center', va='bottom', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('model_dogruluk_karsilastirmasi.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Karışıklık matrisi görselleştirmesi
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    # CNN karışıklık matrisi
    cm = confusion_matrix(y_test, cnn_results['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[0])
    axes[0].set_title('CNN', fontsize=14)
    axes[0].set_xlabel('Tahmin Edilen Sınıf')
    axes[0].set_ylabel('Gerçek Sınıf')
    
    # Diğer modeller için karışıklık matrisi
    for i, (name, results) in enumerate(ml_results.items(), 1):
        cm = confusion_matrix(y_test, results['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[i])
        axes[i].set_title(name, fontsize=14)
        axes[i].set_xlabel('Tahmin Edilen Sınıf')
        axes[i].set_ylabel('Gerçek Sınıf')
    
    # Fazla subplot'ları kaldır
    for i in range(len(ml_results) + 1, len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    plt.savefig('karisiklik_matrisleri.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Özellik önemliliği (Random Forest için)
    rf_model = ml_results['Random Forest']['model']
    feature_importances = rf_model.feature_importances_
    features = df.drop('target', axis=1).columns
    
    # Özellik önemliliğini DataFrame'e dönüştür
    feature_imp_df = pd.DataFrame({
        'Özellik': features,
        'Önem': feature_importances
    }).sort_values(by='Önem', ascending=False)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Önem', y='Özellik', data=feature_imp_df, palette='viridis')
    plt.title('Özellik Önemliliği (Random Forest)', fontsize=16)
    plt.xlabel('Önem Değeri', fontsize=14)
    plt.ylabel('Özellik', fontsize=14)
    plt.tight_layout()
    plt.savefig('ozellik_onemliligi.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Tüm sonuçları tablolaştır
    results_df = pd.DataFrame({
        'Model': model_names,
        'Doğruluk': accuracies
    })
    
    # ROC AUC değerlerini ekle
    auc_values = [roc_auc_cnn]
    for name, results in ml_results.items():
        fpr, tpr, _ = roc_curve(y_test, results['y_pred_prob'])
        auc_value = auc(fpr, tpr)
        auc_values.append(auc_value)
    
    results_df['AUC'] = auc_values
    
    print("\nTüm Modellerin Karşılaştırması:")
    print(results_df.to_string(index=False))
    results_df.to_csv('model_karsilastirma_sonuclari.csv', index=False)
    
    return results_df

# Ana fonksiyon
def main():
    """Tüm analiz sürecini yürütür."""
    print("Kalp Hastalığı Tespiti: Makine Öğrenmesi ve Derin Öğrenme Karşılaştırması")
    print("=" * 80)
    
    # Veri setini yükle ve ön işle
    (X_train, X_test, y_train, y_test, 
     X_train_scaled, X_test_scaled, 
     X_train_cnn, X_test_cnn, 
     y_train_categorical, y_test_categorical,
     df) = load_and_preprocess_data()
    
    # CNN modelini eğit
    cnn_model, cnn_y_pred, cnn_y_pred_prob, cnn_history, cnn_best_params = train_cnn_model(
        X_train_cnn, y_train_categorical, X_test_cnn, y_test_categorical
    )
    
    # CNN sonuçlarını kaydet
    cnn_results = {
        'model': cnn_model,
        'accuracy': accuracy_score(np.argmax(y_test_categorical, axis=1), cnn_y_pred),
        'y_pred': cnn_y_pred,
        'y_pred_prob': cnn_y_pred_prob,
        'history': cnn_history,
        'best_params': cnn_best_params
    }
    
    # Makine öğrenmesi modellerini değerlendir
    ml_results = evaluate_ml_models(X_train_scaled, y_train, X_test_scaled, y_test)
    
    # Sonuçları görselleştir
    results_df = visualize_comparisons(y_test, cnn_results, ml_results, df)
    
    print("\nAnaliz tamamlandı! Sonuçlar ve grafikler kaydedildi.")
    return cnn_results, ml_results, results_df

if __name__ == "__main__":
    main()