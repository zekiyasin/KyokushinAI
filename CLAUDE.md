# CLAUDE.md — KyokushinAI

@AGENTS.md

> Yukarıdaki import yüklenmediyse, herhangi bir şey yapmadan önce [AGENTS.md](AGENTS.md)'yi açın —
> kural kaynağı odur. Bu dosya yalnız Claude Code'a özel notları ekler.

---

## Sık ihlal edilenler

1. **Kaydı olmayan sayı yazılmaz** — her metrik [docs/deney-gunlugu.md](docs/deney-gunlugu.md)'de
   komut + tohum + commit ile durur ([AGENTS.md](AGENTS.md) §5 #1).
2. **Bölme grup bazlıdır** (sporcu-dışarıda / eşleşme-dışarıda); satır bazlı `train_test_split`
   aynı eşleşmeyi iki tarafa koyar (§5 #3). Her metrik tabanla birlikte verilir.
3. **Gerçek ad yazma** — yeni dosyada takma kimlik (A1–A8, R01–R42, E01–E10); yeni kod yalnız
   `data/anon/`'u okur (§5 #6).
4. **Özgün notebook ve `data/` düzenlenmez** (§6); yeni iş `src/kyokushinai/` altında.
5. **Amaç fonksiyonu tektir** — çözücüye özel puan hesabı yazma (§6).
6. **AI istenmedikçe commit atmaz;** `push` / `reset` / `stash` / `restore` asla; co-author satırı
   yok (§2).
7. **Olumsuz sonucu güzelleştirme** — tohum, bölme ya da metrik sonuç için değiştirilmez (§5 #7).

## Orkestrasyon

Varsayılan değildir: oturum normalde işi kendisi yapar. Kullanıcı `/orkestra <iş>` yazınca ya da
açıkça "orkestratör olarak çalış" / "ajan ekibiyle yap" deyince
[.claude/skills/orkestra/SKILL.md](.claude/skills/orkestra/SKILL.md) izlenir.

## Komutlar

```bash
uv sync
```
```bash
uv run ruff check . && uv run pytest
```

```bash
uv run python -m kyokushinai.anonymize      # yalnız arşiv klasöründe (ham veri orada): data/ → data/anon/
```
```bash
uv run python -m kyokushinai.leakcheck data/anon   # ad sızıntısı taraması (yayından önce)
```

## `.claude/`

Yalnız oturum **depo kökünden** başlatıldığında yüklenir.

| Dosya | Ne yapar |
|---|---|
| `settings.json` | İzin listesi (uv / ruff / pytest / okuma amaçlı git serbest; push, reset, stash, restore, clean, filter-repo yasak) ve iki hook. |
| `hooks/protect-generated.sh` (PreToolUse) | Yazmayı engeller: ham veri (`data/`), özgün notebook ve çıktıları (`output/`, `athlete_pair_data/`), `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`. |
| `hooks/docs-reminder.sh` (Stop) | `src/` ya da `tests/` değişip `docs/` / `plans/` / `AGENTS.md` değişmediyse bir kez durdurur: sayı ürettiysen deney günlüğü, bug düzelttiysen incident-log; gerekmiyorsa tek cümleyle neden. |
| `rules/veri.md`, `rules/kod.md` | Yol-kapsamlı hatırlatmalar: o dosyalar açılınca hangi kural önce okunur. |
| `agents/mythos-stratejist.md` | `/orkestra` keşif adımı (Mythos 5.2): problem tanımı, deney tasarımı, kapsam, alt görev listesi. Kod yazmaz. |
| `agents/opus-uzman.md` | Çekirdek iş (Opus 5.5): amaç fonksiyonu, beklenen değer hesabı, RL ortamı ve ajanı, değerlendirme protokolü, zor bug. |
| `agents/sonnet-gelistirici.md` | Standart uygulama (Sonnet 5.5): netleşmiş veri yükleyici, özellik çıkarımı, taban modeller, test, CLI, doküman. |
| `agents/inceleyici.md` | `/orkestra` inceleme adımı (Opus 5.5, salt okur): yazarın gerekçesini görmeden gereksinim, doğruluk, repo kuralları. |
| `agents/yontem-denetcisi.md` | Salt okunur yöntem incelemesi: sızıntı, yanlış hedef, tabansız metrik, kaydı olmayan sayı, tohumsuz koşu. Model / değerlendirme / sonuç değişince çağrılır. |
| `skills/orkestra/` | Yalnız `/orkestra <iş>` ile: işi böler, ajanlara dağıtır, inceleme ve final kontrol şefte. Kendiliğinden çalışmaz. |
