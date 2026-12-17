# ImageWoof200 Köpek Irkı Sınıflandırma

Birbirine çok benzeyen 10 köpek ırkını ayırt eder: beagle, golden retriever, samoyed, shih tzu ve diğerleri.

Sınıf başına sadece 200 eğitim görüntüsü var. Bu yüzden sıfırdan model eğitmek yerine ImageNet'te önceden eğitilmiş EfficientNet-B0 ile **feature extraction** (transfer learning) kullanıldı.

## Veri

- **Kaynak:** [Imagewoof](https://github.com/fastai/imagenette) (fast.ai) veri setinden alınmış küçük bir alt küme (`imagewoof200.zip`)
- **Boyut:** 2.480 RGB görüntü, 10 sınıf

| | Sınıf başına | Toplam |
|---|---|---|
| Train | 200 | 2.000 |
| Test | 48 | 480 |

Sınıflar: `australian_terrier`, `beagle`, `border_terrier`, `dingo`, `english_foxhound`, `golden_retriever`, `old_english_sheepdog`, `rhodesian_ridgeback`, `samoyed`, `shih_tzu`

Veri seti repoya dahil değildir. Notebook'un ilk hücresi `imagewoof200.zip` dosyasını açar. Klasörler `ImageFolder` formatındadır (`train/<sınıf>/`, `test/<sınıf>/`).

## Ön işleme

EfficientNet-B0 ağırlıklarıyla gelen hazır dönüşüm kullanıldı (`weights.transforms()`), train ve test için aynı:

- 256 piksele yeniden boyutlandırma (bicubic), ortadan 224×224 kırpma
- ImageNet mean/std ile normalize

Augmentation kullanılmadı.

## Model

| | |
|---|---|
| Mimari | EfficientNet-B0 (`IMAGENET1K_V1` ağırlıkları) |
| Dondurulan katmanlar | `features` (tüm konvolüsyon blokları) |
| Yeni sınıflandırıcı | `Dropout(0.2)` + `Linear(1280 → 10)` |
| Toplam parametre | 4.020.358 |
| Eğitilen parametre | 12.810 |

`CrossEntropyLoss`, Adam (`lr = 0.001`), batch size 32, 10 epoch, GPU (Colab).

## Sonuçlar

| Epoch | Train loss | Train doğruluğu | Test loss | Test doğruluğu |
|---|---|---|---|---|
| 1 | 1,389 | %68,3 | 0,735 | %85,4 |
| 2 | 0,685 | %85,6 | 0,529 | %86,9 |
| 5 | 0,410 | %89,6 | 0,390 | %88,8 |
| 8 | 0,323 | %91,4 | 0,363 | %89,0 |
| 10 | 0,294 | %92,6 | 0,362 | **%89,0** |

**Gözlemler**

- Model daha ilk epoch'ta %85 test doğruluğuna ulaştı. ImageNet zaten bu ırkları içerdiği için hazır özellikler çok güçlü; sadece son katmanı eğitmek yetti.
- 5. epoch'tan sonra test doğruluğu %88–89'da sabitlendi, test loss da 0,36 civarında durdu. Daha fazla epoch kayda değer kazanç getirmez.
- Train ve test doğruluğu arasındaki fark yaklaşık 3,5 puan. Sadece 12.810 parametre eğitildiği için ciddi bir overfitting yok.

Not: Doğruluk değerleri batch ortalamasıdır. Test seti 15 tam batch'e bölündüğü için test doğruluğu gerçek doğrulukla aynıdır (427 / 480).

## Geliştirme fikirleri

- Train setine augmentation (rastgele kırpma, yatay çevirme) eklemek.
- Son birkaç `features` bloğunu açıp düşük learning rate ile (örneğin `1e-4`) fine-tuning yapmak.
- Confusion matrix ile hangi ırkların karıştırıldığını incelemek (terrier türleri büyük ihtimalle birbirine karışıyor).
- Validation seti ayırıp en iyi epoch'u ona göre seçmek.
