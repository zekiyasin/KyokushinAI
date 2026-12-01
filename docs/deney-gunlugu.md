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
| D-6 | 2026-12-01 | Tam arama, N=8 (315 kura) | k=2, eşit ağırlık: en yüksek puan 28.154561, rastgele kura ortalaması 27.265442; optimum k'ye bağlı |
| D-7 | 2026-12-01 | Optimal kuranın kararlılığı | katılımcı bootstrap'inde ana optimum yinelemelerin 0.4325'inde optimum; örnek dışı kazanç 0.5388 (örnek içi 1.0418) |
| D-8 | 2026-12-01 | Yerel arama, N=8 gerçek veri | bütçe 150: optimumu bulan tohum — tepe tırmanma 15/20, tavlama 10/20, rastgele arama 7/20 |
| D-9 | 2026-12-01 | Yerel arama, SENTETİK N=16/32/64 | iki yerel arama eşit bütçeli rastgele aramayı her hücrede 25/25 geçiyor; tavlama tepe tırmanmadan iyi değil |
| D-10 | 2026-12-01 | Baylı kura araması ve öneri arayüzü sağlaması | N=8 D-6 ile özdeş (28.154561); N=6 (A1–A6, 2 bay) 135 kurada en yüksek 20.199386 (ortalama 19.751127); A1,A2 seri başıyla 6 kurada 20.015447 |
| D-11 | 2026-12-02 | Faz 3 RL vs sezgisel, N=8 gerçek veri | masked_dqn ve maskable_ppo bütçe 500'de 9/10 ve 10/10 optimuma ulaşıyor; tepe tırmanma 150'de 9/10, 500'de 10/10 ve 100× hızlı |
| D-12 | 2026-12-02 | Faz 3 RL vs sezgisel, SENTETİK N=16/32 | RL rastgele aramayı geçiyor ama tüm hücrelerde (0/5) ve eşit sürede tepe tırmanmanın gerisinde kalıyor |

## Kayıtlar

Ortak notlar (D-1 … D-5):

- **Commit:** `d123a2e`. Kayıtlar bu commit'in içeriğiyle aynı çalışma ağacında, commit atılmadan
  hemen önce koşuldu (2026-12-01); komutlar o hash'te aynı çıktıyı verir.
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

Ortak notlar (D-6 … D-9, Faz 2):

- **Commit:** `ded3554` (2026-12-01; Faz 2 modülleri ve testleri bu commit'te kayıtlıdır).
- **Eşleşme değeri:** anket ortalaması (K-6); model araya girmez. Duyarlılık = kişi başına ilk yanıt.
- **Kazanma olasılığı VARSAYIMDIR (K-7):** `p(a yener b) = lojistik(k × (overall_a − overall_b))`;
  maç sonucu verisi yoktur, k kestirilemez. Ana satır k=2. `overall` nesnel güç değil, 10
  değerlendiricinin öznel puanıdır ve sporcunun eşleşmelerinin seyir zevkiyle ilişkilidir: k
  büyüdükçe "çekici" sporcular ilerler ve rastgele kuranın puanı bile yükselir (D-7 ızgarasında
  ortalama 25.5833 → 27.6718). Farklı k'lerin puanları birbiriyle karşılaştırılmaz.
- **Amaç:** oynanan 7 maçın beklenen toplam seyir zevki (K-8: eşit tur ağırlığı; duyarlılık 1-2-4),
  ağaç üzerinde kesin hesap (`objective.Problem.score`); bütün çözücüler aynı fonksiyonu çağırır.
- **Kısıt yok (K-9):** gerçek 8 sporcunun analizi kısıtsızdır.
- **İddia sınırı:** puanlar anketle ölçülen seyir zevki ve bir kazanma varsayımı üzerinedir;
  "gerçekte en iyi kura", seyirci ya da gerçek turnuva hakkında hiçbir şey söylemez (AGENTS §5 #8).
- **Sabitlenenler:** k değerleri, tur ağırlıkları, bütçeler, tohumlar ve çözücü hiperparametreleri
  ilk koşudan önce sabitlendi (beyan; git geçmişiyle doğrulanamaz). Komşuluk düzeltmesi, tohum
  akışlarının ayrılması, N'ye bağlı sentetik akış ve D-7 inceleme / yöntem denetiminden **sonra**
  geldi (incident-log #3, #4).

### D-6 · 2026-12-01 · Tam arama, N=8 (315 kura)

- **Soru:** 8 sporcunun 315 farklı kurası içinde beklenen toplam seyir zevki en yüksek olan hangisi ve rastgele kuradan ne kadar yüksek?
- **Komut:** `uv run python -m kyokushinai.exhaustive` (duyarlılık: `--first-response-only`)
- **Commit / veri:** ortak not · `data/anon/`
- **Tohum(lar):** yok (deterministik)
- **Bölme / protokol:** bölme yok; 315 kuranın tamamı puanlanır; k ∈ {0, 1, 2, 5} × tur ağırlığı {eşit, 1-2-4}
- **Taban:** rastgele kura = 315 kuranın ortalaması (her farklı kura eşit olasılıklı)
- **Sonuç (ana: k=2, eşit ağırlık; n = 315 kura):** en yüksek 28.154561 — `((A1 A2) (A4 A7)) ((A3 A5) (A6 A8))`, tek kura · ortalama 27.265442 · std 0.330583 · medyan 27.236498 · en düşük 26.571032 · en yüksek − ortalama 0.889119 (7 maçta; maç başına kabaca 0.13 puan, 1–5 ölçeği) · en yüksek − en düşük 1.583529.
- **Sonuç (k × ağırlık; en yüksek / ortalama / ana optimumun o hücredeki sırası / regret):**

  | k | ağırlık | en yüksek | ortalama | ana optimumun sırası | regret |
  |---|---|---|---|---|---|
  | 0 | eşit | 27.1167 | 25.5833 | 144 | 1.4792 |
  | 1 | eşit | 27.4237 | 26.6823 | 11 | 0.1472 |
  | 2 | eşit | 28.1546 | 27.2654 | 1 | 0.0000 |
  | 5 | eşit | 28.7346 | 27.6718 | 1 | 0.0000 |
  | 0 | 1-2-4 | 45.2222 | 43.8571 | 117 | 1.2611 |
  | 1 | 1-2-4 | 48.4929 | 47.1457 | 1 | 0.0000 |
  | 2 | 1-2-4 | 50.7956 | 48.8360 | 1 | 0.0000 |
  | 5 | 1-2-4 | 52.2043 | 49.9633 | 1 | 0.0000 |

- **Sonuç (duyarlılık, ilk yanıt; k=2, eşit):** en yüksek 28.343758 (aynı kura) · ortalama 27.433841 · std 0.341837 · en düşük 26.760448 · fark 0.909917.
- **Yorum:** Bu bir **nokta kestirimidir**; "optimal kura budur" diye okunmaz — belirsizliği D-7'dedir. Fark küçüktür ve seçim sonrası olduğu için iyimserdir (D-7). Optimum kazanma varsayımına bağlıdır: k=0 ve k=1'de (eşit ağırlık) başka kuralar en yüksek puanı alır; k=0'da ana kura 144. sıradadır, yani kazanç neredeyse tümüyle "güçlü olan kazanır" varsayımından gelir.

### D-7 · 2026-12-01 · Optimal kuranın kararlılığı (gerçek veri, N=8)

- **Soru:** Anket gürültüsü, özellik değerlendiricisi gürültüsü ve k belirsizliği D-6'nın kurasını ne kadar oynatıyor; "en yüksek − ortalama" farkı seçim yanlılığı taşıyor mu?
- **Komut:** `uv run python -m kyokushinai.stability` (duyarlılık: `--first-response-only`; her biri yaklaşık 25 sn)
- **Commit / veri:** ortak not · `data/anon/`
- **Tohum(lar):** 0 (`SeedSequence([7007, 0])`, üç ayrı akış); 2000 bootstrap, 2000 bölme, 2000 değerlendirici bootstrap'i
- **Bölme / protokol:** (1) `respondent_id` kümeli bootstrap, güç sabit; (2) 21/21 bölünmüş yarı — kura A yarısında seçilir, B yarısında puanlanır; (3) delete-one-respondent jackknife; (4) sabit ince k ızgarası; (5) E01–E10 bootstrap'i, anket sabit. k=2, eşit ağırlık. Betimleyici yeniden örnekleme; anlamlılık testi değildir. Sabit tutulanlar: 8 sporcu, 315 kura, kazanma varsayımı.
- **Taban:** her yinelemede 315 kuranın ortalaması (rastgele kura)
- **Sonuç (ana):**
  - **Bootstrap:** D-6 kurası yinelemelerin 0.4325'inde en yüksek puanlı; en az bir yinelemede en yüksek olan 32 farklı kura var (ikinci en sık 0.2265). D-6 kurasının sırası: medyan 2, %90 23, %97.5 50, en kötü 128; ilk 5'te kalma payı 0.6360, ilk 10'da 0.7590. Regret: ortalama 0.1529, medyan 0.0493, %97.5 0.7214. 1. − 2. kura farkı tam veride 0.1039, bootstrap sd'si 0.4172, işaretin döndüğü pay 0.4160.
  - **Seçim yanlılığı:** D-6 kurası − ortalama: 0.8837 ± 0.2905 (%2.5–97.5: 0.3462–1.4873); her yinelemede yeniden seçilince 1.0366. Bölünmüş yarı: örnek içi 1.0418 ± 0.1929, örnek dışı 0.5388 ± 0.2384 (%2.5–97.5: 0.0082–0.9665); örnek dışı farkın sıfır ya da altında olduğu pay 0.0220; seçilen kuranın örnek dışı sırası medyan 27, %90 87.1.
  - **Jackknife:** 42 çıkarmanın 39'unda D-6 kurası en yüksek; en kötü sıra 4.
  - **k ızgarası (0, 0.25, …, 2, 2.5, 3, 4, 5):** en yüksek puanlı kura k = 1, 1.25 ve 1.5'te değişir; k ≥ 1.5'te D-6 kurasıdır. k=0'da D-6 kurası 144. sırada ve ortalamanın 0.0542 üstündedir.
  - **Değerlendirici bootstrap'i:** D-6 kurası 0.8830 payla en yüksek; 7 farklı kura; sıra en kötü 14.
- **Sonuç (duyarlılık, ilk yanıt):** bootstrap payı 0.4055, 31 farklı kura; ilk 5'te 0.6165, ilk 10'da 0.7435; işaret dönme payı 0.3090; örnek dışı fark 0.5261 ± 0.2387, sıfır ya da altı payı 0.0215; jackknife 40/42; k ızgarasında aynı üç değişim noktası; değerlendirici bootstrap'i 0.8805.
- **Yorum:** İlk kuralar arasındaki fark anket gürültüsünün altındadır: D-6 kurası yinelemelerin yarısından azında en yüksek puanlıdır ve ikinci kurayla sırası sık sık değişir; "tek optimal kura" denemez, "üst sıralardaki birkaç kura ayırt edilemez" denir. "En yüksek − rastgele" farkı seçim yanlılığı taşır; örnek dışında kabaca yarıya iner ama sıfırın üstünde kalır. Kura k < 1.5 varsayımında değişir. Güç tahminindeki belirsizlik kurayı anket gürültüsünden daha az oynatır.

### D-8 · 2026-12-01 · Yerel arama, N=8 gerçek veri (bütçe 50 / 150)

- **Soru:** Bütçeli rastgele arama, tepe tırmanma ve benzetimli tavlama, 315 kuradan az değerlendirmeyle D-6'nın en yüksek puanlı kurasını ne sıklıkla buluyor?
- **Komut:** `uv run python -m kyokushinai.localsearch --part A` (duyarlılık: `--part A --first-response-only`)
- **Commit / veri:** ortak not · `data/anon/`
- **Tohum(lar):** çözücü tohumu 0–19 (akış `default_rng([5005, seed])`); bütçe 50 ve 150
- **Bölme / protokol:** bölme yok; kesin optimum tam aramadan (D-6); k=2, eşit ağırlık. Bütçe = amaç fonksiyonu çağrısı; yeniden değerlendirme bütçeden düşer (rastgele arama yinelemeli çeker). Bütçe ≥ 315 ise tam arama kesindir, sezgisel yöntem gerekmez.
- **Taban:** eşit bütçeli rastgele arama; kesin optimum 28.154561
- **Sonuç (ana; optimumu bulan tohum · optimuma ortalama fark · ortalama sıra · ortalama farklı kura; n = 20 tohum):**

  | Çözücü | Bütçe 50 | Bütçe 150 |
  |---|---|---|
  | rastgele arama | 0/20 · 0.177571 · 6.75 · 46.2 | 7/20 · 0.078129 · 2.40 · 117.2 |
  | tepe tırmanma | 8/20 · 0.094150 · 3.55 · 44.9 | 15/20 · 0.028104 · 1.45 · 102.8 |
  | benzetimli tavlama | 5/20 · 0.104270 · 3.55 · 34.1 | 10/20 · 0.067610 · 2.65 · 56.0 |

- **Sonuç (duyarlılık, ilk yanıt; optimumu bulan tohum):** bütçe 50 — rastgele 0/20, tepe tırmanma 7/20, tavlama 2/20; bütçe 150 — rastgele 7/20, tepe tırmanma 15/20, tavlama 8/20.
- **Yorum:** Tepe tırmanma eşit bütçeli rastgele aramadan sık bulur (bütçe 150'de 15/20'ye 7/20); tavlama arada kalır ve bu sabit, ayarlanmamış çizelgeyle tepe tırmanmanın gerisindedir. 20 tohumluk sayım tohum akışına duyarlıdır (düzeltme turunda yalnız akış değişince rastgele aramanın sayısı oynadı). Sonuç yalnız yöntem sağlamasıdır: 8 sporcuda doğru yöntem tam aramadır, ve D-7'ye göre "optimum"un kendisi gürültü içindedir.

### D-9 · 2026-12-01 · Yerel arama, SENTETİK N=16/32/64

- **Soru:** Eşit değerlendirme bütçesiyle tepe tırmanma ve tavlama, rastgele kuraya ve rastgele aramaya karşı ne kadar kazandırıyor? (**SENTETİK veri**)
- **Komut:** `uv run python -m kyokushinai.localsearch --part B` (yaklaşık 165 sn)
- **Commit / veri:** ortak not · **SENTETİK:** `synthetic.generate(SyntheticSpec(n, seed))`, akış `default_rng([n, seed])`, varsayılan parametreler (açık varsayım; ankete kalibre **değildir**); etiketler `synthetic-n16-seed0` … `synthetic-n64-seed4`
- **Tohum(lar):** örnek tohumu 0–4 × çözücü tohumu 0–4 (akış `[5005, seed]`); bütçe 2 000 ve 10 000; rastgele kura tabanı ayrı akış, örnek başına 2 000 kura
- **Bölme / protokol:** kesin optimum **bilinmez**; k=2 (varsayım), eşit ağırlık; eşli farklar aynı örnek ve aynı tohum indeksiyle. n = 25 koşu; aynı örneğin koşuları bağımsız değildir; standart hata, güven aralığı ya da p-değeri türetilmez.
- **Taban:** (i) tek rastgele kura (örnek başına ortalama ve std); (ii) eşit bütçeli rastgele arama
- **Sonuç — z (rastgele kura std'si biriminde kazanç) · maç başına kazanç · rastgele aramaya eşli fark ort ± sd, kazanılan koşu:**

  | N | Bütçe | rastgele arama | tepe tırmanma | benzetimli tavlama |
  |---|---|---|---|---|
  | 16 | 2 000 | 3.279 · 0.2020 | 4.664 · 0.2868 · +1.2720 ± 0.3158, 25/25 | 4.471 · 0.2749 · +1.0938 ± 0.3714, 25/25 |
  | 16 | 10 000 | 3.647 · 0.2248 | 4.792 · 0.2946 · +1.0469 ± 0.3584, 25/25 | 4.691 · 0.2886 · +0.9569 ± 0.3172, 25/25 |
  | 32 | 2 000 | 3.299 · 0.1381 | 7.410 · 0.3110 · +5.3586 ± 0.7950, 25/25 | 7.290 · 0.3061 · +5.2079 ± 0.8687, 25/25 |
  | 32 | 10 000 | 3.631 · 0.1521 | 7.597 · 0.3189 · +5.1694 ± 0.7621, 25/25 | 7.671 · 0.3220 · +5.2655 ± 0.7422, 25/25 |
  | 64 | 2 000 | 3.357 · 0.1091 | 10.243 · 0.3330 · +14.1058 ± 1.1528, 25/25 | 10.126 · 0.3291 · +13.8628 ± 1.3458, 25/25 |
  | 64 | 10 000 | 3.740 · 0.1216 | 11.401 · 0.3704 · +15.6751 ± 1.0044, 25/25 | 11.364 · 0.3690 · +15.5830 ± 0.9135, 25/25 |

- **Sonuç — tavlama − tepe tırmanma, eşli (ort ± sd; tavlamanın iyi / eşit / kötü olduğu koşu):** N=16: −0.1782 ± 0.2337 (4 / 0 / 21) ve −0.0900 ± 0.1190 (2 / 2 / 21); N=32: −0.1507 ± 0.4864 (10 / 0 / 15) ve +0.0961 ± 0.4061 (17 / 0 / 8); N=64: −0.2430 ± 1.0216 (14 / 0 / 11) ve −0.0921 ± 0.8931 (10 / 0 / 15) — sırasıyla bütçe 2 000 ve 10 000.
- **Yorum:** Sentetik örneklerde iki yerel arama da eşit bütçeli rastgele aramayı her hücrede 25 koşunun 25'inde geçer; maç başına kazanç sporcu sayısıyla artarken rastgele aramanınki azalır. Tavlama tepe tırmanmadan iyi değildir (altı hücrenin beşinde ortalama fark negatif) — bu yalnız bu sabit, ayarlanmamış çizelge için geçerlidir. Kesin optimum bilinmediği için "optimuma yakın" denemez; yalnız "rastgele aramadan iyi" denir. Sonuç tek bir üreteç parametre kümesine dayanır ve **sentetiktir; gerçek 8 sporcuya ya da gerçek turnuvaya mal edilmez.**

### D-10 · 2026-12-01 · Baylı kura araması ve öneri arayüzü sağlaması

- **Soru:** Bay (bye) desteği eklendikten sonra `N=8` sonucu değişmeden korunuyor mu; gerçek anket alt kümesinde (`N=6`, 2 bay) kısıtsız ve seri başı (`A1,A2`) bay önceliğiyle kura puanları nasıl?
- **Komut:** `uv run python -m kyokushinai.recommend recommend`, `uv run python -m kyokushinai.recommend score --bracket "((A1 A2) (A4 A7)) ((A3 A5) (A6 A8))"`, `uv run python -m kyokushinai.recommend recommend --athletes A1,A2,A3,A4,A5,A6` ve `--seeds A1,A2`
- **Commit / veri:** `ded3554` + commit edilmemiş çalışma ağacı · `data/anon/` (`survey_mean`, K-6)
- **Tohum(lar):** yok (N <= 8 için tam arama deterministiktir)
- **Bölme / protokol:** bölme yok; `k=2` (varsayım, K-7), eşit tur ağırlığı (K-8). Çıktılar **seyir zevki vekil (proxy) puanıdır** (K-10); seyirci sayısı tahmin edilmez.
- **Taban:** rastgele geçerli kura (tam arama ortalaması; N=8'de 315 kura, N=6 kısıtsızda 135 kura, N=6 `seeds=A1,A2`'de 6 kura)
- **Sonuç:**
  - `N=8` (`A1–A8`, 0 bay, 7 maç): önerilen kura `((A1 A2) (A4 A7)) ((A3 A5) (A6 A8))`, beklenen toplam 28.154561 (maç başı 4.022080), ortalama 27.265442 ± 0.330583, fark +0.889119 (maç başı +0.127017), `score` komutu sıra 1/315 (%100.00) — D-6 ile birebir özdeş.
  - `N=6` (`A1–A6`, 2 bay, 5 maç, kısıtsız): 135 kura; en yüksek `((A1 BYE) (A2 BYE)) ((A3 A4) (A5 A6))`, toplam 20.199386 (maç başı 4.039877), ortalama 19.751127 ± 0.215246, fark +0.448259 (maç başı +0.089652); k=0'da aynı kura 37. sıradadır (regret 0.544444).
  - `N=6` (`A1–A6`, 2 bay, `--seeds A1,A2`): 6 geçerli kura (`A1` ve `A2` ayrı yarıda ve 1. turda bay); en yüksek `((A1 BYE) (A3 A4)) ((A2 BYE) (A5 A6))`, toplam 20.015447 (maç başı 4.003089), ortalama 19.808240 ± 0.210337, fark +0.207207 (maç başı +0.041441).
- **Yorum:** Bay desteği mevcut `N=8` (D-6) ve yerel arama (D-8) sonuçlarını değiştirmez. `N=6`'da kısıtsız optimumda iki bay zaten `A1` ve `A2`'ye giderken seri başı ayrımı (K-13) eklendiğinde geçerli kura sayısı 135'ten 6'ya düşer ve maksimum puan 0.183939 azalır. Tüm skorlar anket ölçeğinde vekil göstergedir ve `k=2` kazanma varsayımına koşulludur.

### D-11 · 2026-12-02 · Faz 3 RL vs sezgisel, N=8 gerçek veri

- **Soru:** Maskeli Double-DQN (`masked_dqn`) ve `sb3-contrib` `MaskablePPO`, gerçek `N=8` (`A1–A8`) üzerinde geçersiz aksiyon üretmeden tam arama optimumunu (`28.154561`) bulabiliyor mu ve sezgisellere göre ne kadar sürüyor?
- **Komut:** `uv run python -m kyokushinai.rl_benchmark --part A`
- **Commit / veri:** `ded3554` + commit edilmemiş çalışma ağacı · `data/anon/` (`survey_mean`, K-6)
- **Tohum(lar):** `0..9` (`n = 10` tohum); bütçe `150` ve `500` (`Problem.score_indices` çağrısı)
- **Bölme / protokol:** bölme yok; `k=2` (varsayım, K-7), eşit tur ağırlığı (K-8). Tek bir sabit `Problem` üzerinde örnek içi kura araması. Tüm hiperparametreler koşudan önce sabitlendi.
- **Taban:** `exhaustive_search` optimumu `28.154561` (rastgele kura ortalaması `27.265442`); eşit bütçeli `random_search`, `hill_climb`, `simulated_annealing`
- **Sonuç (optimum sayısı · mean_gap · mean_rank · greedy_opt · greedy_gap · ortalama süre, n = 10):**
  - **Bütçe 150:** `random_search` 3/10 · 0.083277 · 2.40 · 0.01s | `hill_climb` 9/10 · 0.010393 · 1.10 · 0.00s | `simulated_annealing` 5/10 · 0.079013 · 3.40 · 0.00s | `masked_dqn` 6/10 · 0.041573 · 1.40 (greedy 6/10 · 0.053907) · 0.24s | `maskable_ppo` 6/10 · 0.050597 · 2.20 (greedy 0/10 · 0.347399) · 0.16s.
  - **Bütçe 500:** `random_search` 6/10 · 0.041573 · 1.40 · 0.02s | `hill_climb` 10/10 · 0.000000 · 1.00 · 0.02s | `simulated_annealing` 8/10 · 0.020787 · 1.20 · 0.02s | `masked_dqn` 9/10 · 0.010393 · 1.10 (greedy 9/10 · 0.012514) · 0.66s | `maskable_ppo` 10/10 · 0.000000 · 1.00 (greedy 0/10 · 0.317824) · 0.53s.
- **Yorum:** İki maskeli RL ajanı da sıfır geçersiz aksiyonla çalışır ve bütçe 500'de en iyi görülen kura olarak optimuma ulaşır (`masked_dqn` 9/10, `maskable_ppo` 10/10). Ancak `N=8`'de doğru yöntem tam aramadır; ayrıca `maskable_ppo`'nun deterministik greedy politikası 0/10 optimuma varırken `hill_climb` bütçe 150'de 9/10 ile daha başarılı ve çok daha hızlıdır.

### D-12 · 2026-12-02 · Faz 3 RL vs sezgisel, SENTETİK N=16/32 (eşit çağrı ve eşit süre)

- **Soru:** Örnek içi kura aramasında `masked_dqn` ve `maskable_ppo`, sentetik `N=16` ve `N=32`'de (`rho=0.7` ve `rho=0.0` duyarlılığı) hem eşit değerlendirme bütçesinde (`2 000` çağrı) hem eşit duvar saati süresinde `hill_climb` ve diğer sezgisellere göre nasıl performans gösteriyor? (**SENTETİK veri**)
- **Komut:** `uv run python -m kyokushinai.rl_benchmark --part all` (Part B + Part C)
- **Commit / veri:** `ded3554` + commit edilmemiş çalışma ağacı · **SENTETİK:** `SyntheticSpec(n, seed=s, rho=rho)`, `s = 0..4` (`n = 5` bağımsız örnek/hücre; akış `default_rng([n, s])`)
- **Tohum(lar):** örnek tohumu = çözücü tohumu `0..4`; rastgele kura tabanı ayrı akışta `2 000` kura
- **Bölme / protokol:** eşit değerlendirme bütçesi `2 000` (Part B, 4 hücre: `N ∈ {16, 32} × rho ∈ {0.7, 0.0}`); eşit duvar saati süresi `N=32, rho=0.7` üzerinde `masked_dqn` süresiyle (`5.55s`, Part C). Kesin optimum bilinmez; `k=2` varsayım (K-7).
- **Taban:** rastgele kura (örnek başına `2 000` örneklem), eşit bütçeli `random_search` ve en güçlü sezgisel `hill_climb`
- **Sonuç — Part B (eşit bütçe `2 000`, `n = 5`; `score · gain · z · greedy_gain · wall_s · diff_vs_hc ± sd (b/t/w)`):**
  - `N=16, rho=0.7`: `random_search` 58.5290 · +3.0285 · z=3.270 · 0.08s · −1.2773 ± 0.3155 (0/0/5) | `hill_climb` **59.8063** · +4.3059 · z=4.674 · 0.08s | `simulated_annealing` 59.5625 · +4.0620 · z=4.413 · 0.09s · −0.2439 ± 0.2691 (1/0/4) | `masked_dqn` 59.2363 · +3.7359 · z=4.062 · g=+2.3230 · 3.45s · −0.5700 ± 0.4267 (0/0/5) | `maskable_ppo` 59.5015 · +4.0011 · z=4.334 · g=+2.9524 · 4.17s · −0.3048 ± 0.2364 (0/0/5).
  - `N=16, rho=0.0`: `random_search` 56.6379 · +2.9221 · z=3.262 · 0.08s · −1.3537 ± 0.2026 (0/0/5) | `hill_climb` **57.9916** · +4.2758 · z=4.793 · 0.08s | `simulated_annealing` 57.7373 · +4.0215 · z=4.503 · 0.09s · −0.2543 ± 0.2911 (1/0/4) | `masked_dqn` 57.4121 · +3.6963 · z=4.133 · g=+2.9933 · 3.45s · −0.5795 ± 0.3557 (0/0/5) | `maskable_ppo` 57.5810 · +3.8652 · z=4.333 · g=+3.3691 · 4.17s · −0.4106 ± 0.2135 (0/0/5).
  - `N=32, rho=0.7`: `random_search` 117.9804 · +4.0294 · z=3.125 · 0.11s · −5.4070 ± 0.6655 (0/0/5) | `hill_climb` 123.3873 · +9.4363 · z=7.314 · 0.11s | `simulated_annealing` **123.5328** · +9.5818 · z=7.424 · 0.11s · +0.1455 ± 0.5241 (3/0/2) | `masked_dqn` 118.8810 · +4.9300 · z=3.841 · g=+1.1627 · 5.55s · −4.5063 ± 1.0500 (0/0/5) | `maskable_ppo` 119.8842 · +5.9332 · z=4.604 · g=+4.3119 · 8.86s · −3.5031 ± 0.5791 (0/0/5).
  - `N=32, rho=0.0`: `random_search` 112.7234 · +4.3753 · z=3.389 · 0.11s · −5.6771 ± 1.0797 (0/0/5) | `hill_climb` **118.4005** · +10.0524 · z=7.779 · 0.11s | `simulated_annealing` 117.9828 · +9.6347 · z=7.455 · 0.11s · −0.4177 ± 0.4702 (1/0/4) | `masked_dqn` 113.1217 · +4.7737 · z=3.698 · g=+0.8478 · 5.53s · −5.2787 ± 0.8014 (0/0/5) | `maskable_ppo` 114.4256 · +6.0776 · z=4.709 · g=+3.6680 · 8.82s · −3.9748 ± 0.9856 (0/0/5).
- **Sonuç — Part C (eşit duvar saati = `5.55s`, `N=32, rho=0.7`, `n = 5`):** `hill_climb` `124.3432` (102 529.8 çağrı, 5.55s) · `simulated_annealing` `124.1769` (100 024.0 çağrı, 5.55s) · `random_search` `119.3330` (101 584.2 çağrı, 5.55s) · `masked_dqn` `118.8810` (2 000 çağrı, 5.55s) · `maskable_ppo` `119.8842` (2 000 çağrı, 8.86s).
- **Yorum (olumsuz sonuç, AGENTS §5 #7):** İki RL yöntemi de her dört sentetik hücrede eşit bütçeli `random_search`'ü geçer (`maskable_ppo` `masked_dqn`'den yüksek puan alır); yani maskeli RL sıfırdan anlamlı politika öğrenir. Buna karşın **hiçbir hücrede (`0/5`) `hill_climb`'ı geçemez** (`N=32`'de fark 3.5–5.3 puan aleyhtedir), `rho=0.0`'da da tablo değişmez ve eşit duvar saatinde `hill_climb` ~50× daha fazla kura değerlendirip hem `masked_dqn`'i hem daha uzun süren `maskable_ppo`'yu açık farkla geride bırakır. Bu problem sınıfında pratik çözücü `N <= 8` için tam arama, `N > 8` için yeniden başlatmalı tepe tırmanmadır. **Sentetiktir; gerçek turnuvaya mal edilmez.**

