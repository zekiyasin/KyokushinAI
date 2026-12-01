# Incident-log

Bug düzeltmesi = kod + buradaki kayıt, aynı değişiklikte (AGENTS §8). Yöntem hatası da bug'dır.
Özgün notebook'un hataları burada değil, [mevcut-durum.md](mevcut-durum.md)'dedir — onlar
düzeltilmedi, yerine yenisi yazılıyor.

## Kayıt biçimi

```markdown
### #<no> · <YYYY-AA-GG> · <başlık>

- **Belirti:**
- **Nerede:** <dosya:satır>
- **Kök neden:**
- **Çözüm:**
- **Koruma:** ✅ test <ad> | ⚠️ doküman <yer> | ❌ yok — <neden>
- **Etkilenen sayılar:** <deney günlüğü D-no'ları ya da "yok">
```

## İndeks

| No | Tarih | Başlık | Koruma |
|---|---|---|---|
| 1 | 2026-12-01 | Uyum aralığı yukarı yanlı (kopya sütunlu bootstrap) | ✅ test |
| 2 | 2026-12-01 | Katılımcı-gruplu bölmede en güçlü taban eksikti | ✅ test |

## Kayıtlar

### #1 · 2026-12-01 · Uyum aralığı yukarı yanlı (kopya sütunlu bootstrap)

- **Belirti:** ICC ve Krippendorff α için basılan %95 aralık nokta kestirimine göre yukarı kaymıştı; yeniden örnekleme ortalaması noktanın üstündeydi.
- **Nerede:** `src/kyokushinai/agreement.py` — kaldırılan `bootstrap_ci`.
- **Kök neden:** Değerlendirici sütunları iadeli çekiliyordu; aynı sütunun kopyaları ayrı değerlendirici sayıldığı ve kendi kopyasıyla tam uyumlu olduğu için uyum her yeniden örneklemede yapay yükseliyordu. Ayrıca aynı `respondent_id`'nin birden çok yanıtı bağımsız sayılıyordu (K-5).
- **Çözüm:** Bootstrap kaldırıldı; `respondent_id` kümeli delete-one jackknife standart hatası ve normal %95 aralık (`jackknife_se`). Nokta kestirimleri değişmedi.
- **Koruma:** ✅ test `test_jackknife_se_hand_computed`, `test_jackknife_removes_all_columns_of_a_respondent` (tests/test_agreement.py)
- **Etkilenen sayılar:** yok — inceleme aşamasında yakalandı, yanlı aralık deney günlüğüne hiç yazılmadı (D-1 düzeltilmiş hâliyle kayıtlı).

### #2 · 2026-12-01 · Katılımcı-gruplu bölmede en güçlü taban eksikti

- **Belirti:** İlk tabloda özellik modelleri üç protokolde de "iki tabanı geçiyor" görünüyordu.
- **Nerede:** `src/kyokushinai/eval.py` (taban listesi), `src/kyokushinai/models.py` (karşılaştırma tablosu).
- **Kök neden:** Katılımcı-gruplu bölmede bütün eşleşmeler iki tarafta da bulunur; en güçlü bariz taban eğitim katılımcılarının eşleşme ortalamasıdır, ama taban listesinde yalnız genel ortalama ve sporcu ortalaması vardı (AGENTS §5 #3). Ayrıca kat yayılımı model tohumu × kat tekrarları üzerinden (n = 40 / 125 / 140) basılıyordu; bu, bağımsız örnek sayısı gibi okunabilirdi.
- **Çözüm:** `PairMean` tabanı ve ona eşli fark sütunu eklendi (yalnız uygulanabildiği protokolde); kat yayılımı model tohumları üzerinden ortalanmış kat MAE'lerinden (n = 8 / 28 / 25) verilir; çıktıya "katlar bağımsız değil" notu ve kazanılan kat sayıları eklendi. Model, özellik kümesi, tohum ve mevcut metrik tanımları değişmedi.
- **Koruma:** ✅ test `test_pair_mean_hand_and_applicability`, `test_pair_mean_respondent_grouped_hand` (tests/test_eval.py) · ⚠️ doküman: deney günlüğü D-3 yorumu
- **Etkilenen sayılar:** yok — yöntem denetiminde yakalandı, eksik tabanlı tablo deney günlüğüne hiç yazılmadı (D-2 … D-4 düzeltilmiş hâliyle kayıtlı).
