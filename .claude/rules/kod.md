---
paths:
  - "src/**/*.py"
  - "tests/**/*.py"
  - "scripts/**/*.py"
  - "pyproject.toml"
---

# Kod: bu dosyalara dokunmadan önce

1. [AGENTS.md](../../AGENTS.md) §5 — hedef gerçek ölçümdür; bölme grup bazlıdır; her metrik tabanla
   ve n ile gelir; her sayı [docs/deney-gunlugu.md](../../docs/deney-gunlugu.md)'de kayıtlıdır.
2. [AGENTS.md](../../AGENTS.md) §6 — amaç fonksiyonu (kura puanı) tek yerde; çözücüye özel puan
   hesabı yazma. Yeni çözücü N=8'de tam aramanın optimumuna karşı sınanır.
3. Rastgelelik tohum alır (numpy, random, torch birlikte); `set` sırasına güvenme.
4. Paket `uv add` ile; `uv.lock` commit'e girer.

Bitirmeden: `uv run ruff check . && uv run pytest`.
