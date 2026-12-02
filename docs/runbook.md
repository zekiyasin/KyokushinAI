# Runbook — Çalıştırma ve Doğrulama Komutları

Tüm komutlar depo kökünden `uv run` ile çalıştırılır (AGENTS §3–§4).

## Doğrulama kapısı

```bash
uv run ruff check . && uv run pytest
uv run python -m kyokushinai.leakcheck data/anon
```

## Faz 1 — Uyum, tabanlar ve seyir zevki modelleri

```bash
uv run python -m kyokushinai.agreement
uv run python -m kyokushinai.eval
uv run python -m kyokushinai.models
uv run python -m kyokushinai.models --first-response-only
uv run python -m kyokushinai.permcheck
```

## Faz 2 — Tam arama, kararlılık ve yerel arama

```bash
uv run python -m kyokushinai.exhaustive
uv run python -m kyokushinai.stability
uv run python -m kyokushinai.localsearch --part A
uv run python -m kyokushinai.localsearch --part B
```

## Faz 2.5 — Fikstür puanlama ve öneri (`recommend`)

Bilinen sporcular (`A1–A8` veya alt kümesi, bay destekli):

```bash
uv run python -m kyokushinai.recommend recommend
uv run python -m kyokushinai.recommend recommend --athletes A1,A2,A3,A4,A5,A6 --seeds A1,A2
uv run python -m kyokushinai.recommend score --bracket "((A1 A2) (A4 A7)) ((A3 A5) (A6 A8))"
```

Yeni katılımcılar için CSV ile (`athlete_id` + `overall` veya 6 özellik; isteğe bağlı
`weight_kg, best_rank, mean_rank, n_results`, `seed`, `group`):

```bash
uv run python -m kyokushinai.recommend recommend --participants katilimcilar.csv --budget 2000
uv run python -m kyokushinai.recommend score --bracket "((P1 BYE) (P3 P4)) ((P2 BYE) (P5 P6))" --participants katilimcilar.csv
```

## Faz 3 — Maskeli RL ve Sezgisel Kıyaslama

```bash
uv run python -m kyokushinai.dqn
uv run python -m kyokushinai.rl_benchmark --part A
uv run python -m kyokushinai.rl_benchmark --part B
uv run python -m kyokushinai.rl_benchmark --part all
```

## Etkileşimli Görsel Arayüz (`ui`)

```bash
uv run python -m kyokushinai.ui --open
```
