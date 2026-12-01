# duzeltme

**Durum:** sürüyor — Faz 1 bitti (2026-12-01); Faz 0'da f0-04 (README) açık; sırada Faz 2 (f2-01)  ·  **Sahip:** zekiyasin  ·  **Başlangıç:** 2026-12-01

## Amaç

Özgün ders notebook'u çalışıyor görünüyor ama ölçtüğü şey iddia ettiği şey değil
([docs/mevcut-durum.md](../../docs/mevcut-durum.md)). Bu plan projeyi savunulabilir hâle getirir:
gerçek anket puanını öğrenen ve dürüstçe değerlendirilen bir model, tek ve doğru bir amaç
fonksiyonu, kesin optimuma karşı sınanmış çözücüler ve çalışan bir RL ajanı. Sonuç iyi de çıksa
kötü de çıksa ölçümüyle yazılır (AGENTS §5 #7). Başarılı olursa aynı fikir Space of Tournament'a
"kura önerisi" olarak taşınır (Faz 4, ayrı repo).

## Bekleyen kararlar

Açık karar yok.

## Kararlar

| # | Karar | Tarih |
|---|---|---|
| K-1 | **Temiz yeni repo.** Gerçek ad taşıyan hiçbir dosya yeni repoya girmez: ham `data/*.csv`, özgün notebook'lar, kökteki ve `output/` / `athlete_pair_data/` altındaki çıktılar, `proje grafik/`, PDF rapor. Yeni repoya giren veri yalnız `data/anon/`. Özgün notebook'un ne yaptığı [docs/mevcut-durum.md](../../docs/mevcut-durum.md)'de kayıtlı. | kullanıcı, 2026-12-01 |
| K-4 | Eski GitHub reposu `KyokushinAI-legacy` adıyla **private arşiv** oldu; bu repo `KyokushinAI` adını aldı. Yereldeki karşılığı `~/Desktop/KyokushinAI-legacy`. | kullanıcı, 2026-12-01 |
| K-2 | Python 3.12 (`.python-version`). PyTorch bu sürümde **denenmedi**; Faz 3'te `uv add torch` ile doğrulanır. | 2026-12-01 |
| K-3 | Faz 3'te RL: **önce kendi maskeli DQN'imiz** (PyTorch; özgün kodun düzeltilmişi), **sonra** karşılaştırma için sb3-contrib MaskablePPO. | kullanıcı, 2026-12-01 |
| K-5 | Aynı addan birden çok anket yanıtı (45 yanıt, 42 farklı ad; R02 iki, R29 üç yanıt, puanları farklı; aynı ad farklı kişiler de olabilir — bilinmiyor): **ana analizde hepsi kalır**; katılımcı-gruplu bölmede aynı `respondent_id` tek tarafta durur. **Duyarlılık:** "kişi başına ilk yanıt" sonucu yanında raporlanır. | kullanıcı, 2026-12-01 |

## Görevler

Kimlik öneki faza göre: `f0-`, `f1-` … Atama: `opus-uzman` / `sonnet-gelistirici`.

### Faz 0 — Temizlik

- [x] f0-01 · pyproject + uv + ruff + pytest iskeleti, `src/kyokushinai/`, `.python-version` · kapı yeşil (2026-12-01)
- [x] f0-02 · anonimleştirme (`python -m kyokushinai.anonymize`): sporcu → A1–A8, anket katılımcısı → R01–R42 (45 yanıt, `response_id` 1–45), özellik değerlendiricisi → E01–E10, zaman damgası silinir; çıktı `data/anon/{ratings,attributes,results}.csv`; ad eşlemesi `private/name-map.json` (gitignore). Ad sızıntısı denetimi: `python -m kyokushinai.leakcheck <klasör>` · 1.260 puan / 80 özellik satırı / 18 derece satırı testle korunuyor (2026-12-01)
- [x] f0-03 · veri yükleyici (`kyokushinai.data`): `data/anon/` tablolarını okur, şemayı doğrular (`SchemaError`), eşleşme başına özet verir; `first_response_only` (K-5 duyarlılığı) · şema testleri (2026-12-01)
- [ ] f0-04 · README — iskelet yazıldı (2026-12-01: durum, veri, özgün notebook'un hataları, plan); Faz 1–3 sonuçları geldikçe güncellenir · sonnet-gelistirici
- [x] f0-05 · temiz repoya geçiş (2026-12-01): yalnız yayımlanacak dosyalar yeni klasöre kopyalandı, ad taraması 0 bulgu / 0 taranamayan, kapı yeşil, tek ilk commit; eski repo private arşiv (K-4).

### Faz 1 — Dürüst seyir zevki modeli

- [x] f1-01 · değerlendirme protokolü (`kyokushinai.eval`): sporcu-dışarıda (8 kat), eşleşme-dışarıda (28 kat), katılımcı-gruplu (5 kat × bölme tohumu 0–4); tabanlar: genel ortalama, sporcu ortalaması, eşleşme ortalaması (yalnız katılımcı-gruplu; denetim sonrası eklendi, incident-log #2) · bölme ve sızıntı testleri · deney günlüğü D-2 (2026-12-01)
- [x] f1-02 · katılımcılar arası uyum (`kyokushinai.agreement`): ICC ve Krippendorff α, katılımcı kümeli jackknife aralığı (incident-log #1) · deney günlüğü D-1 (2026-12-01)
- [x] f1-03 · simetrik eşleşme özellikleri (`kyokushinai.features`): 11 sporcu sütununun mutlak farkı ve toplamı (22 sütun); yaş kategorisi kullanılmadı · `f(a,b) == f(b,a)` testi (2026-12-01)
- [x] f1-04 · modeller (`kyokushinai.models`): ridge, random forest, gradient boosting × özellik kümesi `all` / `overall`; permütasyon sağlaması (`kyokushinai.permcheck`) · deney günlüğü D-3, D-4, D-5 (2026-12-01). **Sonuç:** sporcu-dışarıda ve eşleşme-dışarıda protokollerinde modeller MAE'de tabanları geçiyor; katılımcı-gruplu bölmede eşleşme ortalaması tabanını geçemiyor; Spearman'da karışık. Ayrıntı ve iddia sınırı D-3'te.

**Faz 1'den Faz 2'ye taşınanlar (açık):**

- Özellik değerlendiricileri (E01–E10) ile anket katılımcıları (R01–R42) aynı kişiler mi — yalnız arşivdeki ad eşlemesinden sayılabilir (ad yazmadan, yalnız kesişim sayısı). Sayılana kadar D-3'ün iddia sınırı geçerli.
- Faz 2 hangi seyir zevki değerini kullanacak: bu 8 sporcunun 28 eşleşmesi zaten ölçülü (anket ortalaması doğrudan kullanılabilir); model yalnız ölçülmemiş sporcular için gerekir. Model seçilecekse kural önceden yazılır — D-3 tablosundan "en iyi" satırı seçmek iyimser olur.
- D-1 … D-5 kayıtlarındaki commit alanı, kod commit edilince o hash ile güncellenir.

### Faz 2 — Amaç fonksiyonu ve arama

- [ ] f2-01 · kazanma olasılığı modeli (özellik / derece → p(a yener b)); veri yok, varsayım açıkça yazılır · opus-uzman
- [ ] f2-02 · amaç: turnuvanın beklenen toplam seyir zevki (tur ağırlıklı), ağaç üzerinde tam hesap; kısıtlar: seri başı, aynı kulüp ayrımı · bitti: N=4'te elle hesapla eşleşen test · bağımlı: f2-01 · opus-uzman
- [ ] f2-03 · tam arama (N=8, 315 kura) → kesin optimum ve dağılım · bağımlı: f2-02 · sonnet-gelistirici
- [ ] f2-04 · sentetik sporcu üreteci (N=16/32/64), etiketli (AGENTS §5 #5) · sonnet-gelistirici
- [ ] f2-05 · yerel arama / benzetimli tavlama · bitti: N=8'de optimumu buluyor; N=16–64'te rastgele kuraya karşı ölçüm · bağımlı: f2-03, f2-04 · opus-uzman

### Faz 3 — RL

- [ ] f3-01 · Gymnasium ortamı: slot slot yerleştirme, aksiyon maskesi, ödül = f2-02 amacı · bitti: rastgele politika hiç geçersiz aksiyon üretmiyor (test) · opus-uzman
- [ ] f3-02 · maskeli DQN (PyTorch) · bitti: N=8'de optimuma uzaklık ölçüldü · bağımlı: f3-01 · opus-uzman
- [ ] f3-03 · karşılaştırma: RL / tavlama / rastgele, eşit süre bütçesi, N=8/16/32, ≥5 tohum · bitti: tablo deney günlüğünde, sonuç hangi yönde olursa olsun · bağımlı: f2-05, f3-02 · opus-uzman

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
