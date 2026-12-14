# HAM10000 üzerinde Vision Transformer ile deri lezyonlarının sınıflandırılması

Bu depo, kitap bölümünde anlatılan yedi sınıflı deri lezyonu sınıflandırma deneyinin [Jupyter Notebook dosyasını](HAM10000_ViT_Kitap_Bolumu.ipynb) içerir. Uygulama, HAM10000 veri setindeki 10.015 görüntünün **28 × 28 piksellik RGB** gösterimini kullanır. Veri dağılımlarını inceleyebilir, Vision Transformer (ViT) modelini eğitebilir ve kitap bölümündeki dokuz şekli yeniden üretebilirsiniz.

> **Başlamadan önce** — Notebook mevcut haliyle CUDA destekli bir NVIDIA GPU gerektirir. Keras 3, PyTorch arka ucuyla çalışır.

## 1. Veri setini indirin

1. Kaggle'daki [Skin Cancer MNIST: HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) sayfasını açın. Gerekirse hesabınıza giriş yapın.
2. Aşağıdaki iki CSV dosyasını indirin. Veri setinin tamamını ZIP olarak indirdiyseniz arşivden yalnızca bu iki dosyayı çıkarın.
3. Notebook ile aynı dizinde `data` adlı bir klasör oluşturun. Dosyaları adlarını ve satır sıralarını değiştirmeden doğrudan bu klasöre yerleştirin.

| Dosya | Kullanım amacı |
| --- | --- |
| [HAM10000_metadata.csv](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000?select=HAM10000_metadata.csv) | Lezyon kimliği, tanı, yaş, cinsiyet, anatomik bölge ve tanı doğrulama bilgileri |
| [hmnist_28_28_RGB.csv](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000?select=hmnist_28_28_RGB.csv) | Her görüntü için 2.352 renk kanalı değeri ve sayısal sınıf etiketi |

Özgün JPG görüntülerini, gri tonlamalı CSV dosyalarını veya 8 × 8 sürümlerini indirmeniz gerekmez. Notebook iki tabloyu satır sırasına göre eşleştirir. Tablolardan birini tek başına sıralamak bu eşleşmeyi bozabilir.

**Çalıştırmadan önce klasör yapısı**

```text
HAM10000-Vision-Transformer/
├── README.md
├── HAM10000_ViT_Kitap_Bolumu.ipynb
└── data/
    ├── HAM10000_metadata.csv
    └── hmnist_28_28_RGB.csv
```

## 2. Python ortamını hazırlayın

Depo klasöründe bir terminal açıp sanal ortam oluşturun.

```bash
python -m venv .venv
```

Windows PowerShell kullanıyorsanız ortamı şu komutla etkinleştirin.

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux üzerinde Bash kullanıyorsanız şu komutu çalıştırın.

```bash
source .venv/bin/activate
```

[PyTorch kurulum sayfasından](https://pytorch.org/get-started/locally/) işletim sisteminize ve NVIDIA sürücünüze uygun CUDA destekli PyTorch kurulum komutunu seçip etkin ortamda çalıştırın. Ardından diğer paketleri kurun ve GPU erişimini doğrulayın.

```bash
python -m pip install "keras>=3,<4" numpy pandas matplotlib seaborn scikit-learn jupyterlab ipykernel
python -c "import torch; print(torch.cuda.is_available())"
```

Sonuç `True` olmalıdır. `False` alırsanız notebook ilk kurulum hücresinde durur. NVIDIA sürücüsünü, PyTorch'un CUDA desteğini ve seçili Python ortamını kontrol edin.

## 3. Notebook'u çalıştırın

```bash
python -m ipykernel install --user --name ham10000-vit --display-name "Python (HAM10000 ViT)"
jupyter lab
```

1. JupyterLab'de `HAM10000_ViT_Kitap_Bolumu.ipynb` dosyasını açın.
2. Çekirdek olarak **Python (HAM10000 ViT)** seçin.
3. **Run → Run All Cells** ile hücreleri baştan sona çalıştırın.
4. İlk hücrede veri klasörünü, iki CSV dosyasını ve GPU adını kontrol edin. Veri ayrımından sonra “Ortak lezyon var mı?” çıktısı `False` olmalıdır.

İlk hücrede `StopIteration` hatası alırsanız `data/HAM10000_metadata.csv` yolunu kontrol edin. ZIP arşivinden çıkan ek bir klasörün dosya ile `data/` arasına girmediğinden emin olun.

## 4. Deney düzeni ve sonuçların yorumlanması

Notebook, tanı sınıflarının oranlarını gözeterek benzersiz lezyonların %80'ini eğitime, %20'sini değerlendirmeye ayırır. Aynı lezyona ait görüntüler aynı grupta tutulur. Bir lezyonun birden fazla görüntüsü olabildiği için görüntü sayılarının oranı tam olarak %80 ve %20 olmayabilir.

| Ayar | Değer |
| --- | --- |
| Rastgelelik tohumu | 42 |
| Eğitim süresi | 100 epoch |
| Yığın boyutu | 128 |
| Optimizasyon | Adam, başlangıç öğrenme oranı 0,001 |
| Kayıp fonksiyonu | Kategorik çapraz entropi |
| Sınıf dengesizliği | Eğitimde sınıf ağırlıkları |
| Öğrenme oranı | Doğrulama kaybına göre ReduceLROnPlateau |

Notebook doğruluk, dengeli doğruluk, makro F1, ağırlıklı F1 ve sınıf bazında performans ölçütlerini raporlar. 10.015 görüntünün 6.705'i `nv` sınıfındadır. Bu nedenle genel doğruluğu, dengeli doğruluk ve makro F1 ile birlikte değerlendirin.

> **Değerlendirme sınırı** — Kodda `X_test` olarak adlandırılan küme, eğitim sırasında doğrulama ve öğrenme oranı ayarı için de kullanılır. Sonuçlar bağımsız bir test kümesindeki performansı göstermez. Uygulama eğitim ve araştırma amaçlıdır, klinik tanı için tasarlanmamıştır.

## 5. Üretilen dosyalar

Notebook `figures/` klasörünü otomatik oluşturur. Hücreleri yeniden çalıştırdığınızda aynı adlı çıktılar güncellenir.

| Dosya | İçerik |
| --- | --- |
| `01_sinif_dagilimi.png` | Yedi tanı sınıfındaki görüntü sayıları |
| `02_demografi.png` | Cinsiyet, yaş ve tanı doğrulama türü |
| `03_yas_tani.png` | Tanı sınıflarına göre yaş dağılımı |
| `04_yerlesim.png` | Cinsiyete göre anatomik yerleşim |
| `05_ornek_goruntuler.png` | Her sınıftan beş örnek |
| `06_sinif_ortalama.png` | Sınıfların piksel bazında ortalama görüntüleri |
| `07_ogrenme_egrileri.png` | Eğitim ve doğrulama doğruluğu ile kayıp eğrileri |
| `08_karisiklik.png` | Ham ve satır bazında normalize edilmiş karışıklık matrisleri |
| `09_ornek_tahminler.png` | Gerçek etiketler, model tahminleri ve tahmin skorları |
| `egitim_gecmisi.csv` | Her epoch için eğitim ve doğrulama ölçümleri ile öğrenme oranı |

Model ağırlıkları otomatik olarak kaydedilmez.

## Kaynaklar

- **Kullanılan veri dosyaları** — K. Mader, [Skin Cancer MNIST: HAM10000, Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000). Kullanım ve yeniden dağıtım koşulları için veri seti sayfasındaki lisansı inceleyin.
- **Özgün veri seti** — Tschandl, P., Rosendahl, C. ve Kittler, H. (2018). [The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions](https://doi.org/10.1038/sdata.2018.161). *Scientific Data*, 5, 180161.
- **Vision Transformer** — Dosovitskiy, A. ve diğerleri (2021). [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929). *ICLR*.
