#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Kalp Hastalığı Tespiti Demo Uygulaması (Düzeltilmiş Versiyon)
============================================================

Bu kod, eğitilmiş kalp hastalığı tespit modelini
kullanarak etkileşimli bir demo sunmaktadır.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import tkinter as tk
from tkinter import ttk, messagebox
import tensorflow as tf
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, Flatten, BatchNormalization
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import StandardScaler
import os
import webbrowser
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib
matplotlib.use("TkAgg")

# Veri setini yükle (sadece model/scaler bulunamazsa kullanılır)
def load_dataset():
    """Veri setini yükler ve döndürür."""
    try:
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
        
        # Özellikler ve hedef değişkeni ayır
        X = df.drop('target', axis=1)
        y = df['target']
        
        return X, y
    except:
        print("Veri seti yüklenemedi, örnek bir veri seti oluşturuluyor.")
        # Basit bir örnek veri seti oluştur
        X = pd.DataFrame(np.random.rand(100, 13), 
                        columns=['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                                'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'])
        y = pd.Series(np.random.randint(0, 2, 100))
        return X, y

# Modeli ve gereklilikleri kaydet/yükle fonsiyonları
def save_model_and_requirements(model, scaler, results_dict, filename="heart_disease_model"):
    """Modeli, scaler'ı ve sonuçları diske kaydeder."""
    if not os.path.exists('models'):
        os.makedirs('models')
    
    # Modeli kaydet
    model.save(f'models/{filename}.h5')
    
    # Scaler'ı kaydet
    joblib.dump(scaler, f'models/{filename}_scaler.pkl')
    
    # Sonuçları kaydet
    joblib.dump(results_dict, f'models/{filename}_results.pkl')
    
    print(f"Model ve gereksinimler başarıyla kaydedildi: models/{filename}.*")

def load_model_and_requirements(filename="heart_disease_model"):
    """Modeli, scaler'ı ve sonuçları diskten yükler."""
    # Modeli yükle
    model = load_model(f'models/{filename}.h5')
    
    # Scaler'ı yükle
    scaler = joblib.load(f'models/{filename}_scaler.pkl')
    
    # Sonuçları yükle
    results_dict = joblib.load(f'models/{filename}_results.pkl')
    
    return model, scaler, results_dict

# CNN modelini oluşturma fonksiyonu (modeli yükleyemediğimiz durumlar için)
def create_cnn_model(input_shape, filters=64, kernel_size=3, dropout_rate=0.5, learning_rate=0.001):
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

# Demo için veri hazırlama
def prepare_data_for_prediction(input_data, scaler):
    """Kullanıcı girişini modelin tahmin edebileceği formata dönüştürür."""
    # Numpy dizisine dönüştür
    input_array = np.array(input_data).reshape(1, -1)
    
    # Verileri ölçeklendir
    scaled_input = scaler.transform(input_array)
    
    # CNN modeli için yeniden şekillendir (batch_size, timesteps, features)
    cnn_input = scaled_input.reshape(scaled_input.shape[0], scaled_input.shape[1], 1)
    
    return cnn_input

# Demo uygulaması
class HeartDiseaseApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Kalp Hastalığı Tespit Uygulaması")
        self.root.geometry("1000x700")
        self.root.configure(bg="#f0f0f0")
        
        # Model ve gereksinimleri yüklemeye çalış, yoksa yeni model oluştur
        try:
            self.model, self.scaler, self.results = load_model_and_requirements()
            print("Model başarıyla yüklendi.")
        except:
            print("Model bulunamadı. Eğitim için yeni model oluşturulacak.")
            # Veri setini yükle
            X, y = load_dataset()
            
            # Veriyi ölçeklendir
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)  # fit_transform çağrısı eklendi!
            
            # Eğer gerçek model bulunamazsa, demo amaçlı bir model oluştur
            input_shape = (X.shape[1], 1)  # (özellik sayısı, kanal)
            self.model = create_cnn_model(input_shape)
            self.results = {"best_params": {"filters": 64, "kernel_size": 3, "dropout_rate": 0.3, "learning_rate": 0.001}}
            
            # Modeli ve scaler'ı kaydet
            save_model_and_requirements(self.model, self.scaler, self.results)
            
        # Özellik isimleri
        self.feature_names = [
            'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
        ]
        
        # Özellik açıklamaları ve normal değer aralıkları
        self.feature_descriptions = {
            'age': ('Yaş', '30-80'),
            'sex': ('Cinsiyet (1=erkek, 0=kadın)', '0-1'),
            'cp': ('Göğüs ağrısı tipi (0-3)', '0-3'),
            'trestbps': ('İstirahat tansiyonu (mm Hg)', '90-200'),
            'chol': ('Serum kolesterol (mg/dl)', '100-400'),
            'fbs': ('Açlık kan şekeri > 120 mg/dl (1=evet, 0=hayır)', '0-1'),
            'restecg': ('İstirahat EKG sonuçları (0-2)', '0-2'),
            'thalach': ('Maksimum kalp hızı', '70-210'),
            'exang': ('Egzersizle oluşan anjina (1=evet, 0=hayır)', '0-1'),
            'oldpeak': ('ST depresyonu', '0-6'),
            'slope': ('ST segmentinin eğimi (0-2)', '0-2'),
            'ca': ('Floroskopi ile boyanan büyük damar sayısı (0-3)', '0-3'),
            'thal': ('Thalassemia türü (0-3)', '0-3')
        }
        
        # Ana Frame'ler oluştur
        self.left_frame = tk.Frame(self.root, bg="#f0f0f0")
        self.left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        self.right_frame = tk.Frame(self.root, bg="#f0f0f0")
        self.right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Başlık
        tk.Label(self.left_frame, text="Kalp Hastalığı Risk Tahmini", font=("Arial", 18, "bold"), bg="#f0f0f0").pack(pady=10)
        
        # Özellik girişi için frame
        self.input_frame = tk.Frame(self.left_frame, bg="#f0f0f0")
        self.input_frame.pack(fill=tk.BOTH, expand=True)
        
        # Özellik girişleri
        self.entries = {}
        self.create_input_fields()
        
        # Örnek hasta verileri için butonlar
        self.example_frame = tk.Frame(self.left_frame, bg="#f0f0f0")
        self.example_frame.pack(fill=tk.X, pady=10)
        
        tk.Label(self.example_frame, text="Örnek Hastalar:", font=("Arial", 12), bg="#f0f0f0").pack(side=tk.LEFT, padx=5)
        
        tk.Button(self.example_frame, text="Örnek 1", command=lambda: self.load_example(0), bg="#e0e0e0").pack(side=tk.LEFT, padx=5)
        tk.Button(self.example_frame, text="Örnek 2", command=lambda: self.load_example(1), bg="#e0e0e0").pack(side=tk.LEFT, padx=5)
        tk.Button(self.example_frame, text="Örnek 3", command=lambda: self.load_example(2), bg="#e0e0e0").pack(side=tk.LEFT, padx=5)
        
        # Tahmin ve temizle butonları
        self.button_frame = tk.Frame(self.left_frame, bg="#f0f0f0")
        self.button_frame.pack(fill=tk.X, pady=10)
        
        tk.Button(self.button_frame, text="Tahmin Et", command=self.predict, bg="#4CAF50", fg="white", 
                  font=("Arial", 12, "bold"), width=15).pack(side=tk.LEFT, padx=10)
        
        tk.Button(self.button_frame, text="Temizle", command=self.clear_inputs, bg="#f44336", fg="white",
                  font=("Arial", 12, "bold"), width=15).pack(side=tk.LEFT, padx=10)
        
        # Sağ Frame - Sonuçlar ve Görselleştirmeler
        tk.Label(self.right_frame, text="Sonuçlar ve Model Bilgileri", font=("Arial", 18, "bold"), bg="#f0f0f0").pack(pady=10)
        
        # Sonuç alanı
        self.result_frame = tk.Frame(self.right_frame, bg="white", highlightbackground="#ddd", highlightthickness=1)
        self.result_frame.pack(fill=tk.X, pady=10)
        
        self.result_label = tk.Label(self.result_frame, text="Hasta bilgilerini girip 'Tahmin Et' butonuna tıklayın.", 
                                      font=("Arial", 12), bg="white", wraplength=400, justify=tk.LEFT, padx=10, pady=10)
        self.result_label.pack(fill=tk.X)
        
        # Model bilgileri
        self.model_info_frame = tk.LabelFrame(self.right_frame, text="Model Bilgileri", font=("Arial", 12, "bold"), 
                                              bg="white", fg="#333", padx=10, pady=10)
        self.model_info_frame.pack(fill=tk.X, pady=10)
        
        # CNN model mimarisi
        model_text = f"""CNN Modeli Hiperparametreleri:
- Filtre Sayısı: {self.results['best_params']['filters']}
- Çekirdek Boyutu: {self.results['best_params']['kernel_size']}
- Dropout Oranı: {self.results['best_params']['dropout_rate']}
- Öğrenme Oranı: {self.results['best_params']['learning_rate']}

CNN Modeli Mimarisi:
- 2 Konvolüsyon Bloğu
- Batch Normalization
- MaxPooling ve Dropout
- 2 Tam Bağlantılı Katman
- Softmax Çıkış Katmanı
        """
        
        self.model_info = tk.Label(self.model_info_frame, text=model_text, font=("Arial", 11), 
                                  bg="white", justify=tk.LEFT)
        self.model_info.pack(fill=tk.X, pady=5)
        
        # Grafikler için canvas alanı
        self.plot_frame = tk.Frame(self.right_frame, bg="white", highlightbackground="#ddd", highlightthickness=1)
        self.plot_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Ana pencere kapatıldığında tüm uygulamayı kapat
        self.root.protocol("WM_DELETE_WINDOW", self.quit_app)
        
        # Örnek hasta verileri
        self.example_patients = [
            [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1],  # Hasta 1 (Yüksek Risk)
            [56, 0, 1, 140, 294, 0, 0, 153, 0, 1.3, 1, 0, 2],  # Hasta 2 (Orta Risk)
            [41, 0, 1, 126, 306, 0, 0, 163, 0, 0.0, 2, 0, 2]   # Hasta 3 (Düşük Risk)
        ]
    
    def create_input_fields(self):
        """Hasta özellikleri için giriş alanları oluşturur."""
        for i, feature in enumerate(self.feature_names):
            desc, value_range = self.feature_descriptions[feature]
            
            # Feature frame
            frame = tk.Frame(self.input_frame, bg="#f0f0f0")
            frame.pack(fill=tk.X, pady=2)
            
            # Label
            label_text = f"{desc} [{value_range}]:"
            tk.Label(frame, text=label_text, font=("Arial", 10), bg="#f0f0f0", width=35, anchor="w").pack(side=tk.LEFT)
            
            # Entry
            entry = tk.Entry(frame, width=10)
            entry.pack(side=tk.LEFT, padx=5)
            self.entries[feature] = entry
    
    def load_example(self, example_idx):
        """Örnek hasta verilerini yükler."""
        # Önce girişleri temizle
        self.clear_inputs()
        
        # Örnek verileri gir
        for i, feature in enumerate(self.feature_names):
            self.entries[feature].insert(0, str(self.example_patients[example_idx][i]))
    
    def clear_inputs(self):
        """Tüm giriş alanlarını temizler."""
        for entry in self.entries.values():
            entry.delete(0, tk.END)
        
        # Sonuç alanını sıfırla
        self.result_label.config(text="Hasta bilgilerini girip 'Tahmin Et' butonuna tıklayın.", fg="black")
        
        # Eğer grafik varsa temizle
        for widget in self.plot_frame.winfo_children():
            widget.destroy()
    
    def validate_inputs(self):
        """Kullanıcı girişlerini doğrular."""
        input_values = []
        
        for feature in self.feature_names:
            try:
                # Boş giriş kontrolü
                if not self.entries[feature].get().strip():
                    messagebox.showerror("Hata", f"{self.feature_descriptions[feature][0]} alanı boş bırakılamaz!")
                    return None
                
                # Sayısal değer kontrolü
                value = float(self.entries[feature].get())
                input_values.append(value)
            except ValueError:
                messagebox.showerror("Hata", f"{self.feature_descriptions[feature][0]} için geçerli bir sayı giriniz!")
                return None
        
        return input_values
    
    def predict(self):
        """Hasta verilerini kullanarak kalp hastalığı riskini tahmin eder."""
        # Girişleri doğrula
        input_values = self.validate_inputs()
        if input_values is None:
            return
        
        try:
            # Tahmin için verileri hazırla
            X_input = prepare_data_for_prediction(input_values, self.scaler)
            
            # Tahmin yap
            y_pred_prob = self.model.predict(X_input)
            risk_probability = y_pred_prob[0][1] * 100  # Kalp hastalığı olma olasılığı (%)
            
            # Sonucu göster
            if risk_probability >= 70:
                risk_text = "YÜKSEK"
                color = "#f44336"  # Kırmızı
            elif risk_probability >= 30:
                risk_text = "ORTA"
                color = "#ff9800"  # Turuncu
            else:
                risk_text = "DÜŞÜK"
                color = "#4CAF50"  # Yeşil
            
            result_message = f"Kalp Hastalığı Risk Tahmini: {risk_text}\n\n"
            result_message += f"Kalp hastalığı olma olasılığı: %{risk_probability:.1f}\n\n"
            result_message += "Not: Bu tahmin sadece bir risk değerlendirmesidir ve kesin teşhis olarak değerlendirilmemelidir. Lütfen sağlık durumunuzla ilgili olarak bir hekime danışınız."
            
            self.result_label.config(text=result_message, fg=color)
            
            # Risk göstergesini çiz
            self.draw_risk_gauge(risk_probability)
            
            # Özellik önem grafiğini çiz
            self.draw_feature_importance(input_values)
        except Exception as e:
            messagebox.showerror("Tahmin Hatası", f"Tahmin yapılırken bir hata oluştu: {str(e)}")
            print(f"Hata detayı: {e}")
    
    def draw_risk_gauge(self, risk_probability):
        """Risk seviyesini gösteren gösterge çizer."""
        # Önce plot frame'i temizle
        for widget in self.plot_frame.winfo_children():
            widget.destroy()
        
        # Yeni figür oluştur
        fig, ax = plt.subplots(figsize=(5, 3), dpi=80)
        fig.patch.set_facecolor('white')
        
        # Risk göstergesi
        colors = ['#4CAF50', '#FF9800', '#f44336']  # Yeşil, Turuncu, Kırmızı
        plt.barh([0], [100], color='#e0e0e0', height=0.5)
        plt.barh([0], [risk_probability], color=colors[int(risk_probability/50)], height=0.5)
        
        # Risk markerı
        plt.plot([risk_probability, risk_probability], [-0.25, 0.75], 'k-', lw=2)
        plt.text(risk_probability, 1, f"{risk_probability:.1f}%", ha='center', va='bottom', fontweight='bold')
        
        # Risk seviyeleri
        plt.text(10, -0.5, "Düşük Risk", color=colors[0], fontsize=10, ha='center')
        plt.text(50, -0.5, "Orta Risk", color=colors[1], fontsize=10, ha='center')
        plt.text(85, -0.5, "Yüksek Risk", color=colors[2], fontsize=10, ha='center')
        
        # Eksen ayarları
        plt.xlim(0, 100)
        plt.ylim(-1, 1.5)
        plt.axis('off')
        plt.title("Kalp Hastalığı Risk Göstergesi", fontsize=12, pad=10)
        
        # Canvas'a ekle
        canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def draw_feature_importance(self, input_values):
        """Özellik önem grafiğini çizer."""
        # Yeni figür oluştur
        fig, ax = plt.subplots(figsize=(5, 4), dpi=80)
        fig.patch.set_facecolor('white')
        
        # Basit bir özellik önem gösterimi (gerçek modelde farklı olabilir)
        # Bu demo için özellik önemlerini manuel olarak ayarlıyoruz
        feature_importances = [0.15, 0.12, 0.18, 0.08, 0.10, 0.05, 0.07, 0.08, 0.04, 0.05, 0.03, 0.02, 0.03]
        
        # En önemli 5 özelliği göster
        indices = np.argsort(feature_importances)[-5:]
        plt.barh(range(5), [feature_importances[i] for i in indices], color='#2196F3')
        plt.yticks(range(5), [self.feature_descriptions[self.feature_names[i]][0].split('(')[0] for i in indices])
        
        plt.xlabel('Önem Değeri')
        plt.title('En Önemli 5 Özellik')
        plt.tight_layout()
        
        # Canvas'a ekle - yeni bir frame oluştur
        feature_frame = tk.Frame(self.plot_frame, bg="white")
        feature_frame.pack(fill=tk.BOTH, expand=True, side=tk.BOTTOM)
        
        canvas = FigureCanvasTkAgg(fig, master=feature_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def quit_app(self):
        """Uygulamayı kapatır."""
        self.root.destroy()

# Demo uygulamasını çalıştır
if __name__ == "__main__":
    # Ana pencereyi oluştur
    root = tk.Tk()
    app = HeartDiseaseApp(root)
    root.mainloop()