# Deney günlüğü

Rapora, README'ye ya da başka dokümana giren **her sayı** burada bir kayda dayanır (AGENTS §5 #1).
Kayıt silinmez; geçersiz kalırsa başına "geçersiz: incident-log #N" yazılır.

## Kayıt biçimi

```markdown
### D-<no> · <YYYY-AA-GG> · <kısa ad>

- **Soru:** <bu koşu neyi ölçüyor>
- **Komut:** `uv run …`
- **Commit / veri:** <kısa hash> · <veri dosyası ya da sentetik üreteç + tohumu>
- **Tohum(lar):** <liste>
- **Bölme / protokol:** <sporcu-dışarıda | eşleşme-dışarıda | …>
- **Taban:** <ad> = <değer>
- **Sonuç:** <metrik> = <ortalama ± yayılım>, n = <örnek / kat sayısı>
- **Yorum:** <tek iki cümle; olumsuzsa olumsuz>
```

## İndeks

| No | Tarih | Ad | Sonuç (tek satır) |
|---|---|---|---|
| D-1 | 2026-12-01 | Değerlendiriciler arası uyum | ICC(2,1) 0.2579, ICC(3,k) 0.9579, α_aralık 0.2474 (28 eşleşme × 45 yanıt) |
| D-2 | 2026-12-01 | Tabanlar, üç protokol | athlete_mean MAE 0.457128 (sporcu-dışarıda) · 0.313069 (eşleşme-dışarıda) · 0.367885 (katılımcı-gruplu); pair_mean 0.315512 |
| D-3 | 2026-12-01 | Özellik modelleri ve tabanlar (ana) | sporcu-dışarıda ridge/all MAE 0.200531 (taban 0.457128); katılımcı-gruplu bölmede hiçbir model pair_mean'i belirgin geçmiyor |
| D-4 | 2026-12-01 | Özellik modelleri ve tabanlar (duyarlılık: ilk yanıt) | D-3 ile aynı yön: ridge/all 0.190289, taban 0.433131 |
| D-5 | 2026-12-01 | Permütasyon sağlaması (ridge) | hedef permütasyonu 0/200, özellik permütasyonu 0/1000 – 1/1000 gözleneni yakalıyor |

## Kayıtlar

Ortak notlar (D-1 … D-5):

- **Commit:** kayıtlar `f2dafaf` + commit edilmemiş çalışma ağacı üzerinde koşuldu (2026-12-01);
  sayıları üreten modüller (`data`, `eval`, `agreement`, `features`, `models`, `permcheck`) o hash'te
  yoktur. Kod commit edilince bu satır o hash ile güncellenir.
- **Veri:** `data/anon/` — 8 sporcu, 28 eşleşme, 45 yanıt / 42 `respondent_id`, 1.260 puan.
  Duyarlılık = `first_response_only` (kişi başına en küçük `response_id`; 42 yanıt, 1.176 puan;
  bunun zamanca ilk yanıt olduğu doğrulanamadı — zaman damgası silinmiş). K-5 kararı: ana analizde
  bütün yanıtlar kalır.
- **Hedef:** eşleşme başına ortalama anket puanı (gerçek ölçüm). Katılımcı-gruplu bölmede hedef
  her tarafın kendi katılımcılarının ortalamasıdır.
- **Özellikler:** nesnel ölçüm değildir — 10 değerlendiricinin (E01–E10) 1–5 öznel puanlarının
  sporcu ortalaması ve derece tablosu. E01–E10'un anket katılımcılarıyla (R01–R42) aynı kişiler
  olup olmadığı bu repodan **doğrulanamaz** (ad eşlemesi yalnız arşivde).
- **Yayılım:** `±` kat MAE'lerinin standart sapmasıdır (ddof=1), n kat sayısıdır. Katlar eğitim
  verisini paylaşır, **bağımsız değildir**; bu sayılardan standart hata, güven aralığı ya da
  p-değeri türetilmez. Gerçek örnek birimi 8 sporcudur.
- **Sonradan eklenenler:** hiperparametreler, özellik kümeleri (`all`, `overall`) ve tohumlar ilk
  koşudan önce sabitlendi (beyan; git geçmişiyle doğrulanamaz). `pair_mean` tabanı, kat yayılımının
  n tanımı ve D-5 sağlaması yöntem denetiminden **sonra** eklendi (incident-log #2).

### D-1 · 2026-12-01 · Değerlendiriciler arası uyum

- **Soru:** Değerlendiriciler bir eşleşmenin seyir zevki puanında ne kadar hemfikir; 45 yanıtın eşleşme ortalaması ne kadar güvenilir?
- **Komut:** `uv run python -m kyokushinai.agreement`
- **Commit / veri:** ortak not · `data/anon/ratings.csv`
- **Tohum(lar):** yok (deterministik)
- **Bölme / protokol:** bölme yok; 28 eşleşme × yanıt sütunu matrisi. Aralık: `respondent_id` kümeli delete-one jackknife standart hatası, normal %95. Yalnız değerlendirici örneklemesinin belirsizliğini kapsar; 28 eşleşme / 8 sporcu sabittir. ICC(2,k) ve ICC(3,k) için standart hata biraz şişiktir (bir küme çıkarılınca k da azalır); 42 küme için normal yaklaşım kabadır.
- **Taban:** yok (uyum ölçüsü; α için 0 = şans düzeyi)
- **Sonuç (ana, 45 yanıt, 42 küme):** ICC(2,1) = 0.2579 [0.1657, 0.3501] · ICC(2,k) = 0.9399 [0.9083, 0.9715] · ICC(3,1) = 0.3361 [0.2288, 0.4433] · ICC(3,k) = 0.9579 [0.9353, 0.9805] · α_aralık = 0.2474 [0.1555, 0.3393] · α_sıralı = 0.2804 [0.1903, 0.3705]
- **Sonuç (duyarlılık, 42 yanıt):** ICC(2,1) = 0.2372 [0.1552, 0.3191] · ICC(2,k) = 0.9289 [0.8986, 0.9592] · ICC(3,1) = 0.3101 [0.2147, 0.4055] · ICC(3,k) = 0.9497 [0.9280, 0.9714] · α_aralık = 0.2266 [0.1451, 0.3081] · α_sıralı = 0.2616 [0.1787, 0.3445]
- **Yorum:** Tek bir değerlendiricinin puanı zayıf güvenilir; tam panelin ortalaması yüksek güvenilir. Her eşleşmeyi aynı panel puanladığı için hedefin güvenilirliğine uygun biçim ICC(3,k)'dir; ICC(2,k) farklı bir panelin aynı düzeyi verip vermeyeceğini sorar. ICC bir varyans oranıdır — MAE tabanı ya da ulaşılabilir R² değildir ve yalnız tam panel ortalaması için geçerlidir (katılımcı-gruplu bölmenin test hedefine uygulanmaz).

### D-2 · 2026-12-01 · Tabanlar, üç protokol

- **Soru:** Genel ortalama, toplamsal sporcu etkisi ve (uygulanabildiği yerde) eşleşme ortalaması tabanları eşleşme ortalama puanını ne kadar iyi tahmin ediyor?
- **Komut:** `uv run python -m kyokushinai.eval` (duyarlılık: `--first-response-only`)
- **Commit / veri:** ortak not · `data/anon/ratings.csv`
- **Tohum(lar):** bölme tohumu 0–4 (yalnız katılımcı-gruplu; öbür iki protokol deterministik)
- **Bölme / protokol:** sporcu-dışarıda (8 kat; 7 test / 21 eğitim eşleşmesi) · eşleşme-dışarıda (28 kat) · katılımcı-gruplu (5 kat × 5 tohum = 25 kat)
- **Taban:** bu kayıt tabanların kendisidir.
- **Sonuç (ana) — MAE ort ± kat std (n):**

  | Taban | sporcu-dışarıda | eşleşme-dışarıda | katılımcı-gruplu |
  |---|---|---|---|
  | grand_mean | 0.567611 ± 0.173966 (8) | 0.520752 ± 0.352624 (28) | 0.575417 ± 0.117588 (25) |
  | athlete_mean | 0.457128 ± 0.190189 (8) | 0.313069 ± 0.176435 (28) | 0.367885 ± 0.075996 (25) |
  | pair_mean | uygulanamaz | uygulanamaz | 0.315512 ± 0.084665 (25) |

  Spearman: athlete_mean kat-içi 0.744819 ± 0.378625 (8 kat, kat başına 7 nokta) · katlar dışı birleştirilmiş 0.904534 (28 nokta) · kat-içi 0.819093 ± 0.109718 (25); pair_mean kat-içi 0.834912 ± 0.098735 (25). grand_mean sabit tahmindir, Spearman tanımsız.
- **Sonuç (duyarlılık):** grand_mean 0.528426 ± 0.178951 (8) · 0.485072 ± 0.350231 (28) · 0.551228 ± 0.119045 (25); athlete_mean 0.433131 ± 0.182427 (8) · 0.312358 ± 0.170578 (28) · 0.366960 ± 0.080620 (25); pair_mean 0.315251 ± 0.081789 (25).
- **Yorum:** Sporcu-dışarıda protokolünde athlete_mean dışarıdaki sporcuyu modelleyemez (etkisi 0 alınır); oradaki sayı yalnız rakip etkisini yansıtır. Katılımcı-gruplu bölme tohuma duyarlıdır (tohum ortalamalarının std'si athlete_mean için 0.048837); tek tohumla raporlanmaz.

### D-3 · 2026-12-01 · Özellik modelleri ve tabanlar (ana analiz)

- **Soru:** Sporcu özelliklerinden kurulan ridge / random forest / gradient boosting, eşleşme ortalama puanını tabanlardan daha iyi tahmin ediyor mu?
- **Komut:** `uv run python -m kyokushinai.models` (yaklaşık 41 sn)
- **Commit / veri:** ortak not · `data/anon/{ratings,attributes,results}.csv`
- **Tohum(lar):** bölme 0–4 (katılımcı-gruplu) · model 0–4 (random forest, gradient boosting; ridge deterministik)
- **Bölme / protokol:** D-2 ile aynı katlar. Özellik kümeleri: `all` (22 sütun), `overall` (2 sütun) — ikisi de raporlanır.
- **Taban:** D-2 (aynı koşunun içinde yeniden üretilir).
- **Sonuç — MAE ort ± kat std (n = 8 / 28 / 25):**

  | Model / küme | sporcu-dışarıda | eşleşme-dışarıda | katılımcı-gruplu |
  |---|---|---|---|
  | ridge / all | 0.200531 ± 0.091446 | 0.147590 ± 0.124073 | 0.327063 ± 0.085824 |
  | ridge / overall | 0.208894 ± 0.068835 | 0.198248 ± 0.159687 | 0.354276 ± 0.089812 |
  | random_forest / all | 0.257979 ± 0.097884 | 0.190503 ± 0.175974 | 0.322320 ± 0.084237 |
  | random_forest / overall | 0.328631 ± 0.106453 | 0.229174 ± 0.194765 | 0.338498 ± 0.082458 |
  | gradient_boosting / all | 0.219176 ± 0.104903 | 0.189373 ± 0.182732 | 0.314604 ± 0.086708 |
  | gradient_boosting / overall | 0.252814 ± 0.095777 | 0.186280 ± 0.136960 | 0.312104 ± 0.090671 |

- **Eşli fark — MAE(model) − MAE(taban), aynı katlarda; ort ± std, modelin daha iyi olduğu kat:**

  | Model / küme | sporcu-dışarıda, athlete_mean'e | eşleşme-dışarıda, athlete_mean'e | katılımcı-gruplu, athlete_mean'e | katılımcı-gruplu, pair_mean'e |
  |---|---|---|---|---|
  | ridge / all | −0.256597 ± 0.208465, 8/8 | −0.165479 ± 0.188913, 24/28 | −0.040822 ± 0.027570, 25/25 | +0.011550 ± 0.019698, 6/25 |
  | ridge / overall | −0.248234 ± 0.220865, 8/8 | −0.114820 ± 0.219514, 22/28 | −0.013609 ± 0.039682, 13/25 | +0.038763 ± 0.032657, 2/25 |
  | random_forest / all | −0.199149 ± 0.163082, 7/8 | −0.122566 ± 0.189470, 23/28 | −0.045565 ± 0.032536, 22/25 | +0.006807 ± 0.021315, 9/25 |
  | random_forest / overall | −0.128497 ± 0.114445, 8/8 | −0.083895 ± 0.164286, 18/28 | −0.029386 ± 0.034926, 21/25 | +0.022986 ± 0.029626, 6/25 |
  | gradient_boosting / all | −0.237952 ± 0.165972, 7/8 | −0.123696 ± 0.211760, 20/28 | −0.053281 ± 0.033532, 25/25 | −0.000909 ± 0.007276, 16/25 |
  | gradient_boosting / overall | −0.204314 ± 0.173448, 7/8 | −0.126789 ± 0.197579, 21/28 | −0.055780 ± 0.039397, 23/25 | −0.003408 ± 0.015786, 13/25 |

  grand_mean'e karşı bütün model satırları üç protokolde de daha düşük MAE verir (sporcu-dışarıda −0.238981 … −0.367080).
- **Spearman (MAE'den ayrı okunur):** sporcu-dışarıda kat-içi — ridge/all 0.808127, ridge/overall 0.760666, RF/all 0.692663, RF/overall 0.518300, GB/all 0.751254, GB/overall 0.733260; taban athlete_mean 0.744819 (kat std'leri 0.23–0.53, kat başına 7 nokta). Eşleşme-dışarıda birleştirilmiş — ridge/all 0.952747, ridge/overall 0.883989, RF/all 0.857801, RF/overall 0.776825, GB/all 0.861143, GB/overall 0.876757; taban 0.904534 (büzen tahmincilerde aşağı eğilimli; farklar yorumlanmaz). Katılımcı-gruplu — ridge/all 0.848926, ridge/overall 0.834148, RF/all 0.839325, RF/overall 0.807740, GB/all 0.835935, GB/overall 0.836373; athlete_mean 0.819093, pair_mean 0.834912.
- **Yorum:**
  - **MAE:** sporcu-dışarıda ve eşleşme-dışarıda protokollerinde altı model-küme satırının hepsi iki tabandan (grand_mean, athlete_mean) düşük MAE verir. Sporcu-dışarıda karşılaştırmasında athlete_mean dışarıdaki sporcuyu modelleyemediği için avantajsızdır; bu "yeni sporcu" sorusudur ve kanıt 8 sporcunun birer birer dışarıda bırakılmasıyla sınırlıdır.
  - **Olumsuz sonuç:** katılımcı-gruplu bölmede (yeni katılımcı, aynı eşleşmeler) hiçbir model, eğitim katılımcılarının eşleşme ortalamasını (pair_mean) belirgin biçimde geçmez; ridge ve random forest ondan kötüdür, gradient boosting ayırt edilemez. Özellik modelleri burada eşleşme ortalamasını ezberlemenin ötesinde bir şey katmaz.
  - **Sıralama:** Spearman'da 18 model satırının 9'u athlete_mean'in altındadır; MAE üstünlüğü sıralama üstünlüğü diye okunmaz.
  - **Model seçimi:** altı satır aynı katlarda raporlandı; bu tablodan "en iyi" seçilirse o satırın MAE'si iyimserdir.
  - **İddia sınırı:** sonuç "10 değerlendiricinin öznel özellik puanları, bu 8 sporcu ve bu panelde eşleşme ortalamasını öngörüyor"dur. Özelliklerin seyir zevkini *belirlediği* ya da modelin başka sporculara genellendiği gösterilmedi.

### D-4 · 2026-12-01 · Özellik modelleri ve tabanlar (duyarlılık: kişi başına ilk yanıt)

- **Soru:** D-3'ün sonucu, aynı addan gelen tekrarlı yanıtlar çıkarılınca değişiyor mu (K-5)?
- **Komut:** `uv run python -m kyokushinai.models --first-response-only`
- **Commit / veri:** ortak not · 42 yanıt, 1.176 puan
- **Tohum(lar) / protokol:** D-3 ile aynı
- **Taban:** D-2 duyarlılık satırı (athlete_mean 0.433131 · 0.312358 · 0.366960; pair_mean 0.315251)
- **Sonuç — MAE ort ± kat std (n = 8 / 28 / 25):**

  | Model / küme | sporcu-dışarıda | eşleşme-dışarıda | katılımcı-gruplu | katılımcı-gruplu, pair_mean'e eşli fark |
  |---|---|---|---|---|
  | ridge / all | 0.190289 ± 0.079725 | 0.144823 ± 0.125847 | 0.323045 ± 0.084653 | +0.007794 ± 0.021222, 7/25 |
  | ridge / overall | 0.219211 ± 0.068780 | 0.203495 ± 0.164463 | 0.355073 ± 0.084612 | +0.039822 ± 0.035434, 3/25 |
  | random_forest / all | 0.249989 ± 0.109436 | 0.184449 ± 0.175147 | 0.321484 ± 0.083307 | +0.006233 ± 0.020426, 10/25 |
  | random_forest / overall | 0.329901 ± 0.104886 | 0.230356 ± 0.199212 | 0.339402 ± 0.082117 | +0.024151 ± 0.030701, 6/25 |
  | gradient_boosting / all | 0.211878 ± 0.114605 | 0.182784 ± 0.179593 | 0.314516 ± 0.082870 | −0.000735 ± 0.007209, 14/25 |
  | gradient_boosting / overall | 0.271265 ± 0.103365 | 0.194291 ± 0.148971 | 0.314441 ± 0.084499 | −0.000810 ± 0.014525, 13/25 |

  Sporcu-dışarıda athlete_mean'e eşli fark: ridge/all −0.242842 ± 0.197597 (8/8) … random_forest/overall −0.103230 ± 0.112021 (7/8).
- **Yorum:** Yön ve büyüklük D-3 ile aynıdır; tekrarlı yanıtları çıkarmak hiçbir sonucu çevirmez.

### D-5 · 2026-12-01 · Permütasyon sağlaması (ridge)

- **Soru:** D-3'teki avantaj bir sızıntının ürünü mü — hedefler ya da özellikler karıştırılınca kayboluyor mu?
- **Komut:** `uv run python -m kyokushinai.permcheck` (yaklaşık 160 sn)
- **Commit / veri:** ortak not · ana analiz verisi
- **Tohum(lar):** 0 (tek `default_rng` zinciri; 200 hedef + 1000 özellik permütasyonu)
- **Bölme / protokol:** sporcu-dışarıda ve eşleşme-dışarıda; yalnız ridge (random forest / gradient boosting ve katılımcı-gruplu bölme koşulmadı).
- **Taban:** gözlenen MAE (D-3) ve athlete_mean (D-2)
- **Sonuç — hedef permütasyonu (eşleşme etiketleri 28 eşleşme arasında karışır), permütasyon MAE ort / min, gözleneni yakalayan:** sporcu-dışarıda ridge/all 0.564051 / 0.495276, 0/200 · ridge/overall 0.533192 / 0.469657, 0/200; eşleşme-dışarıda ridge/all 0.549636 / 0.381201, 0/200 · ridge/overall 0.526908 / 0.471926, 0/200.
- **Sonuç — özellik permütasyonu (sporcu tablosunun satırları 8 sporcu arasında karışır), medyan / min, gözleneni yakalayan, athlete_mean'i geçen:** sporcu-dışarıda ridge/all 0.691419 / 0.208521, 0/1000, 127/1000 · ridge/overall 0.579409 / 0.223072, 0/1000, 58/1000; eşleşme-dışarıda ridge/all 0.408441 / 0.143355, 1/1000, 166/1000 · ridge/overall 0.522062 / 0.211868, 0/1000, 13/1000.
- **Yorum:** Hedefler karıştırılınca ridge taban düzeyine döner; özellikler yanlış sporcuya verilince avantaj kaybolur — kod yolunda hedef sızıntısı izi yok. Bu bir sağlamadır, anlamlılık testi değildir (8 sporcu, 8! permütasyon). `all` tablosu tam ranklıdır ve kısmen sporcu kimliği gibi çalışır: rastgele atanmış tabloların 166/1000'i eşleşme-dışarıda athlete_mean'i geçer; bu yüzden eşleşme-dışarıda "tabandan iyi" tek başına özelliklerin bilgi taşıdığını göstermez, ana kanıt sporcu-dışarıda protokolüdür. Bu sağlama, özellik değerlendiricileri ile anket katılımcılarının aynı kişiler olması olasılığını **dışlamaz**.
