# Mevcut durum — özgün notebook

Kaynak: `proje_210102002008.ipynb`, 17 hücre, kayıtlı çıktılarıyla okundu (2026-12-01). Notebook
yeniden koşulmadı; aşağıdaki sayılar notebook'un **kayıtlı çıktılarından** alınmıştır. Notebook ve
ham veri bu repoda değildir (gerçek adlar taşır); private arşiv reposunda durur.

## Veri

| Dosya | İçerik |
|---|---|
| `data/values.csv` | 45 anket yanıtı × 28 eşleşme, 5'li ölçek (Çok kötü … Çok iyi → 1–5) = 1.260 puan. 42 farklı ad: bir ad iki, bir ad üç kez yanıt vermiş ve puanları birbirinden farklı (aynı kişi mi bilinmiyor). |
| `data/<sporcu>.csv` (8 dosya) | Her sporcu için aynı 10 değerlendiricinin 6 özellik puanı (kondisyon, güç, dayanıklılık, teknik, kombinasyon, esneklik) |
| `data/derece.csv` | 8 sporcunun 2022–2024 dereceleri (sıra, sıklet, yaş kategorisi) |

Dosyalar gerçek ad ve zaman damgası taşır (AGENTS §5 #6). Takma kimlikli karşılıkları
`data/anon/` altındadır (`ratings.csv`, `attributes.csv`, `results.csv`); yeni kod onları okur.

## Bilinen hatalar

| # | Hücre | Ne yapıyor | Neden yanlış |
|---|---|---|---|
| 1 | 0 | Sporcu özelliklerini random forest ile "tahmin" ediyor | Tek girdi sporcunun kimliği (one-hot). Model sporcu başına ortalamayı yeniden üretir; ortalama almakla aynı. Ayrıca dört değerlendiricinin satırları iki kez sayılıyor. |
| 2 | 6 | Her eşleşme için "Predicted Seyir Zevki" | Anket satır **sırası** üzerine doğrusal regresyon kurup bir sonraki sıra numarasını tahmin ediyor. Satır sırası anlamsız bir girdi. |
| 3 | 8 | Bu tahmini gerçek anket ortalamasıyla karşılaştırıyor | Kayıtlı çıktı: MAE 0,586 · R² **−0,28** — ortalamayı tahmin etmekten kötü. |
| 4 | 10 | Random forest eğitiyor, R² 0,88 raporluyor | Hedef gerçek ortalama değil, #2'deki tahmin. 28 satır, 22 eğitim / 6 test, tek bölme. Özellikler sıraya bağlı (`_1` / `_2`). |
| 5 | 12 | "Optimal fikstür" özyinelemeli arama | İlk tur eşleşmeleri sabit: sıra bir Python `set`'inden geliyor (koşudan koşuya değişir). Arama kuraları değil, **kazananları** geziyor — yani en zevkli sonucu seçiyor, kurayı değil. |
| 6 | 13 | Rastgele örneklemeyle kura (yarı final ×30, final ×50) | Kazanan, özellik ortalaması yüksek olan sayılıyor; `get_athlete_performance` sporcu ikinci sıradayken de `_1` sütunlarını okuyor. Ağırlıkların gerekçesi yok. |
| 7 | 14–16 | DQN (128-128, replay, ε-greedy, 1.000 bölüm) | Aksiyon uzayı 28'de sabit, geçerli eşleşmeler her adımda azalıyor, maske yok → kayıtlı çıktıda her bölüm "Invalid action" ile bitiyor. Durum yalnız "kim kaldı"; turnuva ağacı durumda yok. |

## Ölçek

8 sporculu tek eleme için farklı kura sayısı 8! / 2⁷ = **315**. Bu boyutta tam arama yeterlidir;
RL'in anlamı ancak N ≥ 16'da (sentetik veriyle) ölçülebilir.

## Repo

README boş; dosya adları öğrenci numaralı; `Untitled-1.ipynb` ve `sunum.ipynb` kopya / sunum
defterleri; bağımlılık dosyası yok; `.DS_Store` commit'li.
