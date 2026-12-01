#!/usr/bin/env sh
# Claude Code PreToolUse hook (Edit|Write|MultiEdit|NotebookEdit).
#
# Yazmaya kapalı yollar:
#   - ham veri (data/ — türetilmiş data/anon/ hariç) ve özgün ders notebook'u + çıktıları: karşılaştırma
#     tabanıdır, elle düzenlenmez (AGENTS.md §6). Dönüşüm script'le yapılır.
#   - üretilmiş / ortam çıktıları: .venv, __pycache__, .ipynb_checkpoints, önbellekler.
# Engelleme: çıkış kodu 2 + stderr iletisi.

input=$(cat)

path=$(printf '%s' "$input" | sed -n 's/.*"file_path" *: *"\([^"]*\)".*/\1/p' | head -1)
[ -n "$path" ] || path=$(printf '%s' "$input" | sed -n 's/.*"notebook_path" *: *"\([^"]*\)".*/\1/p' | head -1)
[ -n "$path" ] || exit 0

root="${CLAUDE_PROJECT_DIR:-$(pwd)}"
rel="${path#"$root"/}"

block() {
  echo "$1: $rel. $2" >&2
  exit 2
}

case "$rel" in
  data/anon/*) ;;
  data/*)
    block "Ham veri elle düzenlenmez" "Dönüşümü bir script'le yap, çıktıyı ayrı klasöre yaz (AGENTS.md §6)." ;;
  proje_210102002008.ipynb|Untitled-1.ipynb|sunum.ipynb|output/*|athlete_pair_data/*|"proje grafik"/*)
    block "Özgün notebook ve çıktıları düzenlenmez" "Yeni iş src/kyokushinai/ altında yazılır (AGENTS.md §6)." ;;
esac

case "$path" in
  */.venv/*|*/__pycache__/*|*/.ipynb_checkpoints/*|*/.pytest_cache/*|*/.ruff_cache/*|*/dist/*|*.egg-info/*)
    block "Üretilmiş çıktı düzenlenmez" "Kaynağı düzenle." ;;
esac

exit 0
