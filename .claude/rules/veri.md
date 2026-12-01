---
paths:
  - "data/**"
  - "output/**"
  - "athlete_pair_data/**"
  - "*.csv"
  - "*.ipynb"
---

# Veri ve özgün notebook: bu dosyalara dokunmadan önce

1. [AGENTS.md](../../AGENTS.md) §5 #6 — `data/` gerçek ad ve zaman damgası taşır. Okuduğun adı yeni
   dosyaya, teste, dokümana, plana ya da rapora **yazma**; takma kimlik kullan (A1–A8, R01–R42, E01–E10). `private/` klasörünü açma.
2. [AGENTS.md](../../AGENTS.md) §6 — ham veri ve özgün notebook düzenlenmez (hook da engeller).
   Dönüşüm script'le; çıktı ayrı klasöre.
3. [docs/mevcut-durum.md](../../docs/mevcut-durum.md) — kökteki `*.csv` ve `output/` dosyaları
   hatalı bir akışın çıktısıdır. `Predicted Seyir Zevki` ve `Model Tahmini Seyir Zevki` sütunları
   **gerçek ölçüm değildir**; hedef ya da girdi olarak kullanma. Gerçek ölçüm `data/anon/ratings.csv`'dir
   (ham karşılığı `data/values.csv`); yeni kod yalnız `data/anon/`'u okur.

Ölçek: 8 sporcu · 28 eşleşme · 45 yanıt (42 farklı katılımcı kimliği) · 1.260 puan · 80 özellik satırı. Yüklediğin tablo bu sayıları vermiyorsa
satır sessizce düşmüştür — dur ve nedenini bul.
