# Derin Öğrenme Projeleri

PyTorch öğrenirken geliştirdiğim derin öğrenme projeleri.

| # | Proje | Görev | Sonuç |
|---|-------|-------|-------|
| 1 | [Iris Sınıflandırma](Iris-Classification/) | Küçük bir MLP ile çok sınıflı sınıflandırma (3 tür) | Test doğruluğu ~%97–100 |
| 2 | [Penguen Sınıflandırma](Penguin-Classification/) | Eksik değer, one-hot encoding ve ölçekleme + MLP (3 tür) | Test doğruluğu %98,5 |
| 3 | [EuroSAT Uydu Görüntüsü Sınıflandırma](EuroSAT-Classification/) | CNN, BatchNorm/Dropout ve ResNet18 transfer learning karşılaştırması (10 sınıf) | Test doğruluğu %95,7 (ResNet18) |
| 4 | [ImageWoof200 Köpek Irkı Sınıflandırma](ImageWoof200/) | EfficientNet-B0 ile feature extraction, sınıf başına 200 görüntü (10 ırk) | Test doğruluğu %89,0 |
| 5 | [Oxford 102 Çiçek Sınıflandırma](Oxford102Flower/) | EfficientNet-B0 ile feature extraction, dengesiz 102 sınıf | Valid doğruluğu %94,3 |

## Kurulum

```bash
pip install -r requirements.txt
```

Ardından ilgili projenin notebook'unu Jupyter'de açın.
