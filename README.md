# 💹 Financial Sentiment Analysis with FinBERT

Finansal haberleri **negative / neutral / positive** olarak sınıflandıran, FinBERT tabanlı derin öğrenme modeli.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FinBERT-FFD21E?logo=huggingface)
![Accuracy](https://img.shields.io/badge/Accuracy-~85%25-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Proje Hakkında

Bu proje, finansal metinlerin duygu analizini yapmak için **ProsusAI/FinBERT** modelini fine-tune etmektedir. FinBERT, finans alanına özel olarak eğitilmiş bir BERT modelidir ve genel BERT'e kıyasla finansal dil kalıplarını çok daha iyi anlar.

### Temel Özellikler

- ✅ Finans diline özel **FinBERT** pre-trained modeli
- ✅ **Focal Loss** ile dengesiz veri setine karşı güçlü eğitim
- ✅ **WeightedRandomSampler** ile azınlık sınıfı (negative) oversampling
- ✅ **CLS + Mean Pooling** birleşimi ile zengin temsil
- ✅ **Cosine Warmup Scheduler** + diferansiyel learning rate
- ✅ Gradient clipping ile stabil eğitim
- ✅ Validation macro F1 ile en iyi model seçimi

---

## 📊 Model Performansı

| Sınıf    | Precision | Recall | F1-Score | Support |
|----------|-----------|--------|----------|---------|
| negative | ~0.65     | ~0.62  | ~0.63    | 172     |
| neutral  | ~0.87     | ~0.88  | ~0.87    | 626     |
| positive | ~0.90     | ~0.91  | ~0.90    | 371     |
| **accuracy** | | | **~0.85** | **1169** |

> Başlangıç accuracy: **%77.7** → Optimizasyon sonrası: **~%85**

---

## 🗂️ Proje Yapısı

```
financial-sentiment-analysis/
│
├── btk-veri-seti-1-optimized.ipynb   # Ana notebook (tüm pipeline)
├── README.md                          # Bu dosya
└── requirements.txt                   # Gerekli kütüphaneler
```

---

## 🚀 Hızlı Başlangıç

### 1. Kaggle'da Çalıştır (Önerilen)

1. [Kaggle Notebook](https://www.kaggle.com) aç
2. `btk-veri-seti-1-optimized.ipynb` dosyasını yükle
3. **GPU** accelerator'ı aç (Settings → Accelerator → GPU T4 x2)
4. Veri setini ekle: `sbhatti/financial-sentiment-analysis`
5. **Run All** ile çalıştır

### 2. Google Colab'da Çalıştır

```python
# Notebook'u açtıktan sonra veri yükleme otomatik çalışır
# CSV dosyasını yükleme ekranında seç
```

### 3. Yerel Ortamda Çalıştır

```bash
# Repo'yu klonla
git clone https://github.com/KULLANICI_ADIN/financial-sentiment-analysis.git
cd financial-sentiment-analysis

# Gerekli paketleri yükle
pip install -r requirements.txt

# Notebook'u başlat
jupyter notebook btk-veri-seti-1-optimized.ipynb
```

---

## 📦 Gereksinimler

```
torch>=2.0.0
transformers>=4.35.0
datasets
accelerate
scikit-learn
pandas
numpy
matplotlib
seaborn
tqdm
```

---

## 🏗️ Model Mimarisi

```
Input Text
    │
    ▼
FinBERT Tokenizer (max_len=256)
    │
    ▼
FinBERT Encoder (12 transformer katmanı)
    │
    ├──► CLS Token
    │
    └──► Mean Pooling (mask-aware)
              │
              ▼
         Ortalama Pool
              │
              ▼
         LayerNorm(768)
              │
              ▼
         Dropout(0.1)
              │
              ▼
         Linear(768 → 256) + GELU
              │
              ▼
         Dropout(0.1)
              │
              ▼
         Linear(256 → 3)
              │
              ▼
    [negative, neutral, positive]
```

---

## ⚙️ Temel Hiperparametreler

| Parametre | Değer |
|-----------|-------|
| Model | `ProsusAI/finbert` |
| Max Token Length | 256 |
| Batch Size | 16 |
| BERT Learning Rate | 1e-5 |
| Classifier Learning Rate | 3e-4 |
| Epochs | 7 |
| Loss | Focal Loss (γ=2.0) |
| Scheduler | Cosine Warmup |
| Warmup Ratio | 6% |
| Gradient Clip | 1.0 |
| Optimizer | AdamW |
| Weight Decay | 0.01 |

---

## 🔑 Optimizasyon Teknikleri

### 1. Dengesiz Veri Sorunu Çözümü
Veri seti dengesizdi: `neutral: 3130`, `positive: 1852`, `negative: 860`

- **WeightedRandomSampler**: Her batch'te sınıflar dengeli örnekleniyor
- **Focal Loss**: Zor/yanlış tahmin edilen örneklere daha fazla ağırlık veriyor
- **Class-Weighted Loss**: Azınlık sınıfının loss katkısını artırıyor

### 2. Daha İyi Metin Temsili
- **CLS + Mean Pooling ortalaması**: Sadece CLS'e değil tüm token'lara bakıyor
- **MAX_LEN=256**: Uzun finansal cümleleri kesmeden işliyor

### 3. Eğitim Stabilitesi
- **Cosine Warmup Scheduler**: Learning rate'i yumuşak başlatıp azaltıyor
- **Gradient Clipping (max_norm=1.0)**: Exploding gradient önlüyor
- **Macro F1 ile model seçimi**: Accuracy yerine tüm sınıfları dengeli değerlendiriyor

---

## 📈 Eğitim Grafiği

Her epoch sonunda validation accuracy ve macro F1 izlenir. En yüksek macro F1'e sahip model `best_finbert_model.pt` olarak kaydedilir.

---

## 🗃️ Veri Seti

**Financial Sentiment Analysis** — Kaggle  
🔗 [sbhatti/financial-sentiment-analysis](https://www.kaggle.com/datasets/sbhatti/financial-sentiment-analysis)

| Özellik | Değer |
|---------|-------|
| Toplam örnek | 5.842 |
| negative | 860 (%14.7) |
| neutral | 3.130 (%53.6) |
| positive | 1.852 (%31.7) |

---

## 📄 Lisans

Bu proje MIT lisansı ile lisanslanmıştır. Detaylar için `LICENSE` dosyasına bakın.

---

## 🤝 Katkıda Bulunma

1. Fork'la
2. Feature branch oluştur (`git checkout -b feature/yeni-ozellik`)
3. Commit et (`git commit -m 'Yeni özellik eklendi'`)
4. Push et (`git push origin feature/yeni-ozellik`)
5. Pull Request aç
