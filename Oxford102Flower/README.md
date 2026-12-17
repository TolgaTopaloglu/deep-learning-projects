# Oxford 102 Çiçek Sınıflandırma

İngiltere'de yaygın görülen 102 çiçek türünü sınıflandırır. Bazı türler birbirine çok benziyor, aynı tür içinde de renk, poz ve ışık farkı büyük.

ImageNet'te önceden eğitilmiş EfficientNet-B0 ile **feature extraction** (transfer learning) kullanıldı: konvolüsyon katmanları donduruldu, sadece yeni sınıflandırıcı eğitildi.

## Veri

- **Kaynak:** [102 Category Flower Dataset](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) (Nilsback ve Zisserman, 2008), Kaggle'daki `oxford_102_flower.zip` sürümü
- **Boyut:** 8.189 RGB görüntü, 102 sınıf

| Klasör | Görüntü | Etiket |
|---|---|---|
| `train/` | 6.552 | Var (`1`–`102` sınıf klasörleri) |
| `valid/` | 818 | Var |
| `test/` | 819 | Yok (Kaggle yarışması için) |

Sınıflar dengesiz: train'de sınıf başına 27 ile 206 arası görüntü var. Sınıf numaralarının çiçek adlarına karşılığı `cat_to_name.json` dosyasında.

`test/` klasöründe etiket olmadığı için doğruluk ölçülemez. Bu yüzden modelin değerlendirmesi `valid/` üzerinde yapıldı.

Veri seti repoya dahil değildir. Notebook'un ilk hücresi `oxford_102_flower.zip` dosyasını açar.

## Ön işleme

EfficientNet-B0 ağırlıklarıyla gelen hazır dönüşüm kullanıldı (`weights.transforms()`), train ve valid için aynı:

- 256 piksele yeniden boyutlandırma (bicubic), ortadan 224×224 kırpma
- ImageNet mean/std ile normalize

Augmentation kullanılmadı.

## Model

| | |
|---|---|
| Mimari | EfficientNet-B0 (`IMAGENET1K_V1` ağırlıkları) |
| Dondurulan katmanlar | `features` (tüm konvolüsyon blokları) |
| Yeni sınıflandırıcı | `Dropout(0.2)` + `Linear(1280 → 102)` |
| Toplam parametre | 4.138.210 |
| Eğitilen parametre | 130.662 |

`CrossEntropyLoss`, Adam (`lr = 0.001`), batch size 32, 10 epoch, GPU (Colab).

## Sonuçlar

| Epoch | Train loss | Train doğruluğu | Valid loss | Valid doğruluğu |
|---|---|---|---|---|
| 1 | 2,349 | %59,8 | 1,028 | %87,3 |
| 2 | 0,780 | %89,7 | 0,608 | %92,1 |
| 5 | 0,265 | %96,5 | 0,339 | %93,9 |
| 8 | 0,155 | %97,8 | 0,286 | %94,1 |
| 10 | 0,118 | %98,6 | 0,264 | **%94,3** |

**Gözlemler**

- Model ilk epoch'ta %87 valid doğruluğuna ulaştı. 102 sınıf ve sınıf başına az görüntüye rağmen ImageNet özellikleri çiçekleri ayırmaya yetiyor.
- Valid loss 10 epoch boyunca her epoch düştü. Train ile valid doğruluğu arasında yaklaşık 4 puan fark var, ama valid loss yükselmediği için overfitting başlamadı. Birkaç epoch daha eğitmek küçük bir kazanç getirebilir.
- 5. epoch'tan sonra valid doğruluğu %93,5–94,3 aralığında yavaşça arttı.

Not: Doğruluk değerleri batch ortalamasıdır. Son batch daha küçük olduğu için gerçek doğruluktan ±0,1 puan sapabilir. Notebook çıktısında valid sonuçları "Test" olarak etiketlenmiştir.
