# KyokushinAI — AI ve Katkı Sözleşmesi

**Bu dosya projenin tek kural kaynağıdır.** Her AI ajanı ve her yeni katkıcı buradan başlar;
[CLAUDE.md](CLAUDE.md) buraya işaret eden ince bir dosyadır. Kuralı **burada** değiştirin; bölüm
numaraları başka dokümanlardan `AGENTS.md §N` olarak anılır, numarayı kaydırmayın.

---

## 1. Yapı ve nereden başlanır

Proje: 8 sporcunun 28 olası eşleşmesi için anketle toplanan "seyir zevki" puanlarından bir model
kurup turnuva kurasını (bracket) bu modele göre optimize etmek. Bir üniversite dersi notebook'u
olarak başladı; düzeltme çalışması tamamlandı ([plans/_arsiv/duzeltme/](plans/_arsiv/duzeltme/README.md)).

```
KyokushinAI/
├── data/anon/            takma kimlikli veri: ratings.csv, attributes.csv, results.csv — PROJENİN VERİSİ BUDUR
├── src/kyokushinai/      paket: anonymize (ham → data/anon), leakcheck (ad sızıntısı taraması)
├── tests/                pytest
├── docs/                 INDEX.md, mevcut-durum.md, deney-gunlugu.md, incident-log.md
└── plans/                çok oturumlu iş planları
```

Ham veri (gerçek adlar), özgün ders notebook'u ve çıktıları **bu repoda yoktur**; private arşiv
reposunda (`KyokushinAI-legacy`) durur ve buraya hiçbir biçimde taşınmaz (§5 #6).

1. [docs/INDEX.md](docs/INDEX.md) — konu → doküman haritası.
2. [docs/mevcut-durum.md](docs/mevcut-durum.md) — özgün notebook'un ne yaptığı ve bilinen hataları.
3. İşin planı: `plans/<iş>/README.md`.
4. Bir sayı ya da sonuç soruluyorsa [docs/deney-gunlugu.md](docs/deney-gunlugu.md).

## 2. Git

| Kural | Ayrıntı |
|---|---|
| **AI istenmedikçe commit atmaz.** | `push`, `reset`, `stash`, `restore`, `checkout -- <dosya>`, `clean` **asla**. Dal değiştirmek de istenmedikçe yok. |
| **Geçmiş yeniden yazılmaz.** | `filter-repo`, `rebase`, force-push yalnız kullanıcının o iş için verdiği açık onayla (bkz. §5 anonimleştirme). |
| **Commit mesajı** | `<type>(<kapsam>): <kısa açıklama>` — İngilizce (`feat`, `fix`, `refactor`, `chore`, `docs`, `test`). Kapsam: `data`, `model`, `search`, `rl`, `docs`. **Co-author satırı yok**; commit kullanıcının adıyla atılır. |
| **Commit'e girmeyenler** | `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, `.DS_Store`, model ağırlıkları (`*.pt`), `.claude/settings.local.json`. `uv.lock` **girer**. |

## 3. Ortam

- Paket yöneticisi **uv**; `pip install` ile ortam kurulmaz. Bağımlılık `uv add <paket>`
  (geliştirme aracı `uv add --dev`).
- Python **3.12** (`.python-version`; uv kendi indirir, sistem Python'u kullanılmaz). PyTorch bu
  ortamda henüz **denenmedi** — Faz 3'te `uv add torch` ile doğrulanır.
- Rastgelelik içeren her şey tohum alır (`seed` parametresi; numpy, random, torch birlikte).
  Tohumsuz koşunun sonucu rapora yazılmaz.

## 4. Doğrulama önce

- Kapı: `uv run ruff check . && uv run pytest`. Bugün **temizdir**; çıkan her kırmızı yenidir,
  "zaten vardı" denmez.
- "Bitti" demeden önce kapı koşulur ve çıktısı okunur. Alt ajanın "testler yeşil" demesi kanıt
  değildir.
- Doğrulanamayan adım raporda **açıkça** yazılır ("eğitim koşulmadı", "N=32'de denenmedi").

## 5. Uydurma veri ve uydurma sonuç yok

Bu projenin en pahalı hatası buradan çıktı (bkz. [docs/mevcut-durum.md](docs/mevcut-durum.md)).

| # | Kural |
|---|---|
| 1 | **Rapora, README'ye, dokümana giren her sayı** [docs/deney-gunlugu.md](docs/deney-gunlugu.md)'de bir kayda dayanır: komut, tohum, commit, veri sürümü. Kaydı olmayan sayı yazılmaz; "yaklaşık", "beklenen" sayı uydurulmaz. |
| 2 | **Hedef değişken gerçek ölçümdür.** Bir modelin çıktısı başka bir modelin hedefi yapılmaz (özgün notebook'taki hata). Türetilmiş hedef kullanılıyorsa adıyla ve gerekçesiyle yazılır. |
| 3 | **Değerlendirme, modelin göreceği soruya uyar.** Aynı eşleşmenin ya da aynı sporcunun satırları eğitim ve test arasında bölünmez; bölme grup bazlıdır (sporcu-dışarıda / eşleşme-dışarıda). Her metrik bir **tabanla** (genel ortalama, rastgele kura) birlikte verilir. |
| 4 | **Örnek sayısı yazılır.** 8 sporcu, 28 eşleşme, 45 anket yanıtı (42 farklı ad — üç yanıt aynı adlardan, plans/_arsiv/duzeltme K-5), 1.260 puan; sporcu başına 10 değerlendiriciden 6 özellik puanı. Küçük kümede tek bölmenin R²'si raporlanmaz; kat ortalaması ve yayılımı verilir. |
| 5 | **Sentetik veri sentetik diye etiketlenir** — dosya adında, sütunda ve raporda. Sentetik sonuç gerçek veriye mal edilmez. |
| 6 | **Kişisel veri:** ham `data/*.csv`, özgün notebook'lar ve çıktıları gerçek sporcu ve katılımcı adları ile zaman damgaları taşır. Yeni dosyaya, teste, dokümana, plana, commit mesajına gerçek ad **yazılmaz**; takma kimlik kullanılır (sporcu A1–A8, anket katılımcısı R01–R42, özellik değerlendiricisi E01–E10). Yeni kod yalnız `data/anon/`'u okur. Karar (kullanıcı, 2026-12-01): **temiz yeni repo** — ad taşıyan dosyalar yeni repoya girmez (plans/_arsiv/duzeltme K-1, f0-05); yayından önce `uv run python -m kyokushinai.leakcheck <klasör>` 0 bulgu vermelidir. Bu takma adlandırmadır, tam anonimlik değil: derece tablosu (yıl, sıklet, sıra) sporcuyu tanıyan birine kimliği ele verebilir. |
| 7 | **Olumsuz sonuç sonuçtur.** Model tabanı geçemiyorsa ya da RL basit aramayı geçemiyorsa bu yazılır; metrik, bölme ya da tohum sonucu güzelleştirmek için değiştirilmez. |
| 8 | **İddia sınırı:** "gerçek turnuvada kullanıldı", "seyirci sayısını artırdı" gibi cümleler kanıtı olmadan hiçbir dosyaya girmez. Projede seyirci verisi yoktur; hedef anketle ölçülen seyir zevkidir. |

## 6. Görev biçimi

- Görev hangi dosya kümesini kapsıyorsa yalnız ona dokunulur; kapsam dışı fark rapora yazılır.
- **Özgün notebook (`proje_210102002008.ipynb`) ve onun çıktıları düzeltilmez** — karşılaştırma
  tabanıdır; bu repoda değil, private arşivdedir. Yeni iş `src/kyokushinai/` altında yazılır; notebook yalnız ince bir gösterim katmanı
  olabilir (mantık pakette, test edilebilir).
- `data/anon/` elle düzenlenmez: arşiv klasöründeki ham veriden `uv run python -m kyokushinai.anonymize`
  ile üretilir; biçimi değişecekse script ve testi değişir, çıktı arşivden yeniden üretilip buraya kopyalanır.
- Amaç fonksiyonu (kura puanı) tek yerde tanımlanır; tam arama, yerel arama ve RL **aynı**
  fonksiyonu çağırır. Çözücüye özel puan hesabı yazılmaz — karşılaştırma anlamsızlaşır.
- N=8'de tam arama (315 farklı kura) kesin optimumu verir; her yeni çözücü önce buna karşı sınanır.

## 7. Ders repoya yazılır

| Ne | Nereye |
|---|---|
| Koşulan deney, ölçülen sayı | [docs/deney-gunlugu.md](docs/deney-gunlugu.md) |
| Yaşanmış bug (belirti, kök neden, çözüm, koruma) | [docs/incident-log.md](docs/incident-log.md) (§8) |
| Özgün notebook hakkında yeni bulgu | [docs/mevcut-durum.md](docs/mevcut-durum.md) |
| Değişmez kural (incelemede geri çevrilen) | bu dosya |
| Claude Code'a özel "sık ihlal edilen" not | [CLAUDE.md](CLAUDE.md) (kısa; kural burada kalır) |
| Çok oturumlu iş planı | [plans/](plans/README.md) (§9) |

## 8. Incident-log

- **Bug düzeltmesi = kod + incident-log kaydı, aynı değişiklikte.** Kayıt: belirti, nerede, kök
  neden, çözüm, **koruma** (✅ test / ⚠️ doküman / ❌ yok ve neden).
- Yöntem hatası da bug'dır (sızıntı, yanlış hedef, yanlış bölme): bir sayıyı değiştiriyorsa
  deney günlüğündeki eski kayıt silinmez, "geçersiz: incident-log #N" diye işaretlenir.
- Kayıt numarası artar ve değiştirilmez.

## 9. Plan düzeni

- Çok oturumlu iş `plans/<iş-adı>/README.md` altında açılır ([şablon](plans/README.md)).
- Plan dosyası §2–§8'i **ezmez**.
- Biten plan `plans/_arsiv/`'e taşınır; kalıcı bilgi önce §7'deki yerine yazılır.
