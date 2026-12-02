# duzeltme

**Durum:** bitti — Faz 0–3 tamamlandı ve arşivlendi (2026-12-02); Faz 4 (Space of Tournament, ayrı repo) ayrı planda değerlendirilecek  ·  **Sahip:** zekiyasin  ·  **Başlangıç:** 2026-12-01

## Amaç

Özgün ders notebook'u çalışıyor görünüyor ama ölçtüğü şey iddia ettiği şey değil
([docs/mevcut-durum.md](../../../docs/mevcut-durum.md)). Bu plan projeyi savunulabilir hâle getirir:
gerçek anket puanını öğrenen ve dürüstçe değerlendirilen bir model, tek ve doğru bir amaç
fonksiyonu, kesin optimuma karşı sınanmış çözücüler ve çalışan bir RL ajanı. Sonuç iyi de çıksa
kötü de çıksa ölçümüyle yazılır (AGENTS §5 #7). Başarılı olursa aynı fikir Space of Tournament'a
"kura önerisi" olarak taşınır (Faz 4, ayrı repo).

## Bekleyen kararlar

Açık karar yok.

## Kararlar

| # | Karar | Tarih |
|---|---|---|
| K-1 | **Temiz yeni repo.** Gerçek ad taşıyan hiçbir dosya yeni repoya girmez: ham `data/*.csv`, özgün notebook'lar, kökteki ve `output/` / `athlete_pair_data/` altındaki çıktılar, `proje grafik/`, PDF rapor. Yeni repoya giren veri yalnız `data/anon/`. Özgün notebook'un ne yaptığı [docs/mevcut-durum.md](../../../docs/mevcut-durum.md)'de kayıtlı. | kullanıcı, 2026-12-01 |
| K-4 | Eski GitHub reposu `KyokushinAI-legacy` adıyla **private arşiv** oldu; bu repo `KyokushinAI` adını aldı. Yereldeki karşılığı `~/Desktop/KyokushinAI-legacy`. | kullanıcı, 2026-12-01 |
| K-2 | Python 3.12 (`.python-version`). PyTorch bu sürümde **denenmedi**; Faz 3'te `uv add torch` ile doğrulanır. | 2026-12-01 |
| K-3 | Faz 3'te RL: **önce kendi maskeli DQN'imiz** (PyTorch; özgün kodun düzeltilmişi), **sonra** karşılaştırma için sb3-contrib MaskablePPO. | kullanıcı, 2026-12-01 |
| K-5 | Aynı addan birden çok anket yanıtı (45 yanıt, 42 farklı ad; R02 iki, R29 üç yanıt, puanları farklı; aynı ad farklı kişiler de olabilir — bilinmiyor): **ana analizde hepsi kalır**; katılımcı-gruplu bölmede aynı `respondent_id` tek tarafta durur. **Duyarlılık:** "kişi başına ilk yanıt" sonucu yanında raporlanır. | kullanıcı, 2026-12-01 |
| K-6 | Faz 2'de 8 gerçek sporcunun eşleşme değeri **anket ortalamasıdır** (45 yanıt; ölçülü 28 eşleşme). Model araya girmez. Sentetik sporcuların değerleri üreteçten gelir ve sentetik diye etiketlenir. | kullanıcı, 2026-12-01 |
| K-7 | Kazanma olasılığı **varsayımdır** (maç sonucu verisi yok): `p(a yener b) = lojistik(k × (overall_a − overall_b))`, `overall` = altı özellik ortalamasının ortalaması. `k` veriyle kestirilemez; sonuç **k ∈ {0, 1, 2, 5}** için verilir (k=0 yazı-tura; ana satır k=2; değerler koşudan önce sabitlendi) ve optimal kuranın k'ye bağlılığı raporlanır. | kullanıcı, 2026-12-01 |
| K-8 | Tur ağırlığı: ana analizde **eşit** (her maç 1) — amaç oynanan maçların beklenen toplam seyir zevki. Duyarlılık: sonraki tur iki kat (N=8'de 1, 2, 4). | kullanıcı, 2026-12-01 |
| K-9 | Kısıtlar (seri başı, aynı kulüp ayrımı): mekanizma amaç modülünde isteğe bağlı girdi olarak bulunur ve sentetik etiketlerle test edilir; **gerçek 8 sporcunun analizi kısıtsızdır** (veride kulüp ve resmî seri başı yok; uydurma etiket atanmaz). | kullanıcı, 2026-12-01 |
| K-10 | **Vekil (proxy) gösterge ve iddia sınırı:** Projede gerçek seyirci sayısı verisi yoktur (AGENTS §5 #8). "Seyir zevki puanı arttıkça seyirci ilgisi de paralel artar" varsayımıyla fikstür puanlama ve öneri **beklenen seyir zevki puanı** (ve rastgele kuraya göre sıra/yüzdelik dilim) üzerinden yapılır; hiçbir çıktı kişi/seyirci sayısı tahmini üretmez ve bu sınır her çıktıda açıkça yazılır. | kullanıcı, 2026-12-01 |
| K-11 | **Sıralama:** Faz 3 (RL)'den önce **Faz 2.5** (bay destekli uçtan uca fikstür puanlama ve katılımcıdan en iyi fikstür önerisi) yapılır; ardından Faz 3 (RL) gelir. | kullanıcı, 2026-12-01 |
| K-12 | **Yeni katılımcı girdisi ve otomatik model seçimi:** Anketi olmayan yeni katılımcılar için model girdiye göre otomatik seçilir — kilo ve geçmiş derece verilmişse `ridge/all` (22 sütun), verilmemişse yalnızca 6 özellik veya `overall` üzerinden `ridge/overall` (2 sütun) kullanılır (eksik veri uydurulmaz, AGENTS §5 #5). Bilinen `A1–A8` sporcularında ana kaynak yine doğrudan anket ortalamasıdır (K-6). Çıktıda modelin yalnız 8 sporcuyla eğitildiği (D-3 iddia sınırı) açıkça belirtilir. | kullanıcı, 2026-12-01 |
| K-13 | **Bay geçme (bye) kuralı:** Herhangi bir `N >= 2` katılımcı sayısı desteklenir (`M = 2**ceil(log2(N))`, `B = M - N` bay). Baylar yalnız 1. turdadır ve bay-bay eşleşmesi yasaktır; bay geçen sporcu 2. tura 1 olasılıkla çıkar, bay maçının seyir zevki katkısı 0'dır (oynanan maç sayısı her zaman `N - 1`). Baylar özdeştir (kanonik form, sayım ve yerel arama komşuluğunda kopya üretmez). Seri başı (`seeds`) verilmişse baylar önce en üst seri başlarına gider; seri başı yoksa arama en uygun bay yerleşimini seçer; hazır fikstür puanlanırken kullanıcının bay yerleşimi korunur. | kullanıcı, 2026-12-01 |

## Görevler

Kimlik öneki faza göre: `f0-`, `f1-` … Atama: `opus-uzman` / `sonnet-gelistirici`.

### Faz 0 — Temizlik

- [x] f0-01 · pyproject + uv + ruff + pytest iskeleti, `src/kyokushinai/`, `.python-version` · kapı yeşil (2026-12-01)
- [x] f0-02 · anonimleştirme (`python -m kyokushinai.anonymize`): sporcu → A1–A8, anket katılımcısı → R01–R42 (45 yanıt, `response_id` 1–45), özellik değerlendiricisi → E01–E10, zaman damgası silinir; çıktı `data/anon/{ratings,attributes,results}.csv`; ad eşlemesi `private/name-map.json` (gitignore). Ad sızıntısı denetimi: `python -m kyokushinai.leakcheck <klasör>` · 1.260 puan / 80 özellik satırı / 18 derece satırı testle korunuyor (2026-12-01)
- [x] f0-03 · veri yükleyici (`kyokushinai.data`): `data/anon/` tablolarını okur, şemayı doğrular (`SchemaError`), eşleşme başına özet verir; `first_response_only` (K-5 duyarlılığı) · şema testleri (2026-12-01)
- [x] f0-04 · README — Faz 1–3 bulguları, iddia sınırları ve `recommend` CLI ile tamamlandı (2026-12-02) · sonnet-gelistirici
- [x] f0-05 · temiz repoya geçiş (2026-12-01): yalnız yayımlanacak dosyalar yeni klasöre kopyalandı, ad taraması 0 bulgu / 0 taranamayan, kapı yeşil, tek ilk commit; eski repo private arşiv (K-4).

### Faz 1 — Dürüst seyir zevki modeli

- [x] f1-01 · değerlendirme protokolü (`kyokushinai.eval`): sporcu-dışarıda (8 kat), eşleşme-dışarıda (28 kat), katılımcı-gruplu (5 kat × bölme tohumu 0–4); tabanlar: genel ortalama, sporcu ortalaması, eşleşme ortalaması (yalnız katılımcı-gruplu; denetim sonrası eklendi, incident-log #2) · bölme ve sızıntı testleri · deney günlüğü D-2 (2026-12-01)
- [x] f1-02 · katılımcılar arası uyum (`kyokushinai.agreement`): ICC ve Krippendorff α, katılımcı kümeli jackknife aralığı (incident-log #1) · deney günlüğü D-1 (2026-12-01)
- [x] f1-03 · simetrik eşleşme özellikleri (`kyokushinai.features`): 11 sporcu sütununun mutlak farkı ve toplamı (22 sütun); yaş kategorisi kullanılmadı · `f(a,b) == f(b,a)` testi (2026-12-01)
- [x] f1-04 · modeller (`kyokushinai.models`): ridge, random forest, gradient boosting × özellik kümesi `all` / `overall`; permütasyon sağlaması (`kyokushinai.permcheck`) · deney günlüğü D-3, D-4, D-5 (2026-12-01). **Sonuç:** sporcu-dışarıda ve eşleşme-dışarıda protokollerinde modeller MAE'de tabanları geçiyor; katılımcı-gruplu bölmede eşleşme ortalaması tabanını geçemiyor; Spearman'da karışık. Ayrıntı ve iddia sınırı D-3'te.

**Faz 1'den Faz 2'ye taşınanlar (açık):**

- Özellik değerlendiricileri (E01–E10) ile anket katılımcıları (R01–R42) aynı kişiler mi — yalnız arşivdeki ad eşlemesinden sayılabilir (ad yazmadan, yalnız kesişim sayısı). Sayılana kadar D-3'ün iddia sınırı geçerli.

### Faz 2 — Amaç fonksiyonu ve arama

- [x] f2-01 · kazanma olasılığı modeli (`kyokushinai.winprob`): `lojistik(k × overall farkı)`, k ∈ {0, 1, 2, 5}; varsayım olduğu kodda ve çıktılarda yazılı (K-7) (2026-12-01)
- [x] f2-02 · amaç (`kyokushinai.objective`): beklenen toplam seyir zevki (tur ağırlıklı), ağaç üzerinde kesin hesap; kanonik kura, 315 kuranın sayımı; kısıt mekanizması (seri başı ayrımı; aynı gruptan ilk tur eşleşmesi yok — en dar kural) sentetik etiketlerle testli · N=4 elle hesap ve N=8 kaba kuvvet testleri (2026-12-01)
- [x] f2-03 · tam arama (`kyokushinai.exhaustive`) ve kararlılık (`kyokushinai.stability`; denetim sonrası eklendi) · deney günlüğü D-6, D-7 (2026-12-01). **Sonuç:** en yüksek puanlı kura rastgele kuradan az farklı, anket gürültüsü altında kararsız ve kazanma varsayımına bağlı; ayrıntı D-7'de.
- [x] f2-04 · sentetik sporcu üreteci (`kyokushinai.synthetic`): N'ye bağlı tohumlu akış (incident-log #4), her çıktı "synthetic" etiketli, `data/` altına yazmaz; parametreler açık varsayım (2026-12-01)
- [x] f2-05 · yerel arama / benzetimli tavlama (`kyokushinai.localsearch`): rastgele arama, tepe tırmanma, tavlama; ortak bütçe sayacı · deney günlüğü D-8, D-9 (2026-12-01). "N=8'de optimumu buluyor" ölçütü **bütçeye bağlı** karşılandı: bütçe 150'de (315'in altı) tepe tırmanma 15/20, tavlama 10/20 tohumda; bütçe ≫ 315 testi yalnız doğruluk sağlamasıdır. Sentetik N=16–64'te iki yerel arama eşit bütçeli rastgele aramayı geçiyor; tavlama tepe tırmanmadan iyi değil (incident-log #3).

**Faz 2'den Faz 3'e taşınanlar (açık):**

- N=8'de RL'in ölçülecek bir avantajı yoktur (tam arama kesin; D-7'ye göre "optimum" zaten gürültü içinde). Faz 3'ün anlamlı karşılaştırması sentetik N ≥ 16'da, **tepe tırmanmaya** karşıdır — D-9'da en güçlü taban odur, rastgele arama değil.
- Sentetik sonuçlar tek bir üreteç parametre kümesine dayanıyor; f3-03 karşılaştırmasında üreteç duyarlılığı (ör. güç–çekicilik ilişkisi olmadan) ayrıca koşulmalı.
- Kulüp ayrımı en dar kuralla (ilk tur) uygulandı; "olabildiğince geç karşılaşma" kuralı istenirse bu bir kullanıcı kararıdır.

### Faz 2.5 — Fikstür puanlama ve öneri (bay destekli)

- [x] f2b-01 · bay geçme (bye) desteği (`kyokushinai.objective`, `exhaustive`, `localsearch`): `N >= 2` için `BYE` slotu, bay-bay yasağı, seri başı bay önceliği (K-13), bay özdeşliğini koruyan kanonik form / sayım / komşuluk; mevcut `N = 2**m` davranışı ve tüm Faz 2 sonuçları korunur · deney günlüğü D-10 (2026-12-01)
- [x] f2b-02 · yeni katılımcılar için seyir zevki tahmin köprüsü (`kyokushinai.recommend`): `data/anon/` üzerinde eğitilen `ridge/all` (kilo + derece varsa) veya `ridge/overall` (yalnız 6 özellik / `overall` varsa) ile simetrik tahmini eşleşme matrisi + `winprob` (`k ∈ {0, 1, 2, 5}`, ana `k=2`) → `Problem`; bilinen `A1–A8` sporcularında anket ortalaması (K-6, K-12) (2026-12-01)
- [x] f2b-03 · fikstür puanlama ve en iyi fikstür öneri API + CLI (`score` / `recommend`): `score_fixture` / `recommend_fixture` (`N <= 8` tam arama, `N > 8` `hill_climb`), tur kırılımı, rastgele taban ve `k` duyarlılığı; çıktıda vekil gösterge (K-10), 8-sporcu eğitim sınırı (K-12) ve kazanma varsayımı (K-7) uyarısı · deney günlüğü D-10 (2026-12-01)

### Faz 3 — RL

Kapsam: RL sabit bir `Problem` örneği üzerinde **örnek içi kura araması** çözer (özgün notebook'taki tek-örnekli DQN'in doğrudan düzeltilmiş karşılığı; örnekler arası genelleme / GNN kapsam dışıdır). Ödül yalnız bölüm sonunda `Problem.score` ile verilir; ilk slotu sabitleyen kanonik simetri kırma kullanılabilir.

- [x] f3-01 · Gymnasium ortamı (`kyokushinai.env`): slot slot yerleştirme, çıkmazsız ve bay destekli aksiyon maskesi, ilk slot simetri kırma, ödül = `Problem.score_indices` · 200 rastgele masked bölümde sıfır geçersiz aksiyon ve N=4/5 tam kapsama testli (2026-12-02)
- [x] f3-02 · maskeli Double-DQN (`kyokushinai.dqn`, PyTorch) · `N=8` gerçek veride bütçe 150'de 6/10, 500'de 9/10 optimum (`greedy` 9/10); deney günlüğü D-11 (2026-12-02)
- [x] f3-02b · karşılaştırma ajanı: `sb3-contrib` `MaskablePPO` (`kyokushinai.rl_benchmark`) · geçersiz aksiyonsuz çalıştı; `N=8` bütçe 500'de en iyi görülen 10/10 optimum (`greedy` 0/10); deney günlüğü D-11 (2026-12-02)
- [x] f3-03 · karşılaştırma (`kyokushinai.rl_benchmark`): 5 çözücü, eşit çağrı (`2 000`) ve eşit duvar saati (`5.55s`), `N=8` (gerçek) + sentetik `N=16/32 × rho={0.7, 0.0}` (`5` bağımsız örnek) · RL rastgele aramayı geçiyor ama tüm hücrelerde (0/5) ve eşit sürede `hill_climb`'ın gerisinde kalıyor; deney günlüğü D-11, D-12 (2026-12-02)

### Faz 4 — Space of Tournament (ayrı repo, ayrı plan)

Faz 3 sonuçlarına göre karar verilir. Taslak: seyir zevki yerine gerçek maç verisinden (canlı skor
olayları, sonuçlar, sıralama puanı) "çekişmeli maç" hedefi; mevcut tohumlanabilir kuranın ürettiği
K geçerli kurayı puanlayıp en iyisini tohumuyla önermek; C# ile. **Açık ürün sorusu:** resmi kura
tarafsız olmalıdır — özellik isteğe bağlı (gösteri / özel turnuva) ya da yalnız "kura kalite puanı"
olarak kalmalı.

## Doğrulama

- Her faz sonunda kapı (`uv run ruff check . && uv run pytest`) + o fazın deney günlüğü kayıtları.
- Faz 1: model tabanı geçiyor mu — geçmiyorsa bu sonuç yazılır, Faz 2 anket ortalamalarını doğrudan
  kullanarak devam eder.
- Faz 2–3: her çözücü N=8'de tam aramanın optimumuna karşı.
- Faz 2.5: baylı N=3/5/6 elle hesap ve kaba kuvvet sağlaması; yeni katılımcılarda otomatik `ridge/all` vs `ridge/overall` seçimi; çıktılarda vekil gösterge (K-10) ve kazanma varsayımı (K-7) sınırlarının görünmesi.
