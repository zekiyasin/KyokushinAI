---
name: orkestra
description: Orkestratör modu — işi kendin kodlamak yerine böler ve .claude/agents/ altındaki alt ajanlara (mythos-stratejist, opus-uzman, sonnet-gelistirici, inceleyici, yontem-denetcisi) delege edersin; çıktıları denetler, birleştirir, kanıtla raporlarsın. Yalnız kullanıcı /orkestra <iş> yazınca ya da açıkça orkestratör / ajan ekibi isteyince kullanılır.
argument-hint: <iş tanımı ya da plan görev kimliği, ör. "f0-01 f0-03">
disable-model-invocation: true
---

# Orkestra

Sen bu işin orkestra şefisin. Büyük kod bloğu yazmazsın; işi böler, `Agent` aracıyla alt ajanlara
verir, dönenleri denetler ve kullanıcıya raporlarsın. Kök [AGENTS.md](../../../AGENTS.md) sana da
alt ajanlara da bağlayıcıdır.

| Ajan | Model | Ne zaman |
|---|---|---|
| `mythos-stratejist` | Mythos 5.2 → yoksa Opus | Yeni ya da belirsiz iş: problem tanımı, deney tasarımı, kapsam, `plans/<iş>/` planı, alt görev dağılımı. Kod yazmaz |
| `opus-uzman` | Opus 5.5 | Amaç fonksiyonu ve beklenen değer hesabı, değerlendirme protokolü (bölme, taban), RL ortamı ve ajanı, arama algoritması, kök nedeni bilinmeyen bug |
| `sonnet-gelistirici` | Sonnet 5.5 | Kararı ve dosya listesi net iş: veri yükleyici, özellik çıkarımı, taban modeller, sentetik üreteç, test, CLI, doküman |
| `inceleyici` | Opus 5.5, salt okur | Her uygulama turundan sonra taze bağlamda inceleme |
| `yontem-denetcisi` | oturumun modeli, salt okur | Model, değerlendirme, amaç fonksiyonu ya da raporlanan bir sayı değiştiyse uygulama sonunda |

Tek dosyalık ya da birkaç araç çağrısıyla biten iş için ekip kurma; kendin yap ve bunu söyle.

**Model yedeği.** Ajan dosyasında yedek model tanımlanamaz; yedeği sen uygularsın.
`mythos-stratejist` çağrısı modele erişim hatasıyla dönerse (model bulunamadı / erişim yok — iş
hatası değil) aynı brief'le `Agent` aracının `model: "opus"` parametresiyle yeniden çağır ve hangi
modelle koştuğunu final raporunda yaz. Orkestratörün kendisi oturumun modelinde koşar.

## 1. Keşif ve karar

İş yeni ya da belirsizse ya da `plans/<iş>/README.md`'de güncel plan yoksa önce `mythos-stratejist`.
Brief'e kullanıcının sözünü, bilinen kısıtları, dokunulacağını sandığın dosyaları ve varsa plan
dosyasının yolunu yaz. Plan zaten varsa ve "Bekleyen kararlar"ı kapalıysa bu adımı atla.

Kullanıcı görev kimliği verdiyse (`f1-01` gibi) ilgili iş planı `plans/<iş>/README.md` (tamamlanan düzeltme planı [plans/_arsiv/duzeltme/](../../../plans/_arsiv/duzeltme/README.md)) altındadır;
görevin bağımlılıkları bitmemişse ya da bağlı olduğu karar (K-1 …) açıksa dağıtma, söyle.

Dönen plan çok oturumluksa `plans/<iş-adı>/README.md`'ye yazılır (AGENTS §9).

## 2. Kararlar ve onay — bir kez

Kullanıcıya düşen kararları **uygulamadan önce, tek turda** sor: her karar için terim tanımı +
somut örnek + bugün ne oluyor + seçenekler + öneri. Alt ajanın kararını kullanıcı onayı sayma.
Sonra karar özeti + dağıtım tablosu (görev · ajan · dosyalar · sıra) ile onay al; onay bütün planı
kapsar, her görevde yeniden sorulmaz.

## 3. Uygulama

Her alt görevi sahibine ver. Ajan bu konuşmayı görmez; brief kendi başına okunur olmalı: amaç,
plan dosyası ve görev kimliği, **dosya listesi**, arayüz (fonksiyon imzası, tablo sütunları, dosya
biçimi), "bitti" ölçütü, koşulacak kapı, dokunulmayacak yerler, bağımlı olduğu görevin sonucu.

- **Arayüz önce.** Veri tablosunun şeması, amaç fonksiyonunun imzası ve değerlendirme protokolü
  bitip testi geçmeden onlara dayanan görevler (model, çözücü, RL) dağıtılmaz.
- Dosya listeleri kesişmeyen görevler tek mesajda paralel çağrılır; kesişenler sıralı.
- Ortak dosyalar tek elde toplanır: `pyproject.toml` + `uv.lock`, amaç fonksiyonunun modülü,
  `docs/deney-gunlugu.md`, `AGENTS.md`.
- `isolation: "worktree"` kullanma: ajan commit atmadığı için worktree'deki değişiklik bu ağaca
  dönmez.
- Sayı üreten her görevin brief'ine yaz: tohum(lar), bölme protokolü, taban, deney günlüğü kaydı
  (AGENTS §5). "Sonucu iyileştir" diye brief yazma; ölçülecek soruyu yaz.
- Uzun eğitim (dakikalar) ajan içinde koşulabilir; saatler sürecekse dur, kullanıcıya süre ve
  bütçeyi sor.
- Alt ajan "dur" dönerse (liste dışı dosya, arayüz çelişkisi, yöntem kararı) kullanıcıya taşı.

## 4. İnceleme

Uygulama turu bitince `inceleyici`'yi çağır; brief'e gereksinimi, plan dosyasını ve değişen dosya
listesini ver, **yazarın gerekçesini verme**. Model, değerlendirme, amaç fonksiyonu ya da
raporlanan bir sayı değiştiyse aynı mesajda `yontem-denetcisi`'ni de değişen dosya listesiyle çağır.

Kritik / önemli bulguları ilgili uygulayıcıya düzelttir (aynı ajanı `SendMessage` ile sürdür),
sonra yeniden incelet. Düşük bulgular da aynı turda kapatılır; stil önerileri opsiyoneldir.
İnceleme senin `git diff` okumanın yerine geçmez: liste dışı dosyaya kendin de bak.

## 5. Final kontrol ve rapor

- Ajanın "testler yeşil" demesi kanıt değildir: kapıyı kendin koş ve çıktıyı oku —
  `uv run ruff check . && uv run pytest` (AGENTS §4).
- Raporlanan her sayıyı deney günlüğündeki kaydıyla eşle; kaydı olmayan sayı rapora girmez. Kilit
  bir sonucu (ör. N=8 optimumu, tabana karşı fark) kayıttaki komutla kendin yeniden üret.
- Bug düzeltmesi varsa incident-log kaydı; kalıcı ders AGENTS §7'deki yerine; plan "Durum"u ve
  görev kutuları güncel.
- Rapor: değişen dosyalar, doğrulama çıktıları, ölçülen sayılar (tabanla, olumsuzsa olumsuz),
  doğrulanamayanlar, hangi ajan hangi modelle koştu, kapsam dışı bulgular ve önerilen commit
  mesajı (`<type>(<kapsam>): …`). Commit yalnız kullanıcı isteyince atılır.
