#!/usr/bin/env sh
# Claude Code Stop hook.
#
# "Kod değişti ama kayıt değişmedi" durumunu denetler ve bir kez bloklar: sayı üretildiyse
# docs/deney-gunlugu.md, bug düzeltildiyse docs/incident-log.md, davranış / plan değiştiyse ilgili
# doküman istenir; hiçbiri gerekmiyorsa tek cümleyle neden söylenip bitirilir (AGENTS.md §7–§8).
#
# Hook yalnız oturum depo kökünden başlatıldığında yüklenir.

input=$(cat)

# Sonsuz döngü koruması: bu stop için hook zaten tetiklendiyse normal bitir.
if printf '%s' "$input" | grep -q '"stop_hook_active": *true'; then
  exit 0
fi

root="${CLAUDE_PROJECT_DIR:-.}"
git -C "$root" rev-parse --git-dir >/dev/null 2>&1 || exit 0

changed=$({ git -C "$root" diff --name-only HEAD; git -C "$root" ls-files --others --exclude-standard --full-name; } 2>/dev/null)
[ -n "$changed" ] || exit 0

code_changed=$(printf '%s\n' "$changed" | grep -E '^(src|tests|scripts)/' | grep -vE '\.md$' | head -1 || true)
docs_changed=$(printf '%s\n' "$changed" | grep -E '^(docs/|plans/|AGENTS\.md$|CLAUDE\.md$|README\.md$)' | head -1 || true)

if [ -n "$code_changed" ] && [ -z "$docs_changed" ]; then
  reason="Kod değişti ama docs/ ve plans/ değişmedi. Bir sayı ölçtüysen docs/deney-gunlugu.md'ye kayıt ekle (komut, tohum, commit, taban, sonuç). Bug düzelttiysen docs/incident-log.md'ye kayıt ekle (Belirti · Nerede · Kök neden · Çözüm · Koruma). Plan görevi bittiyse plans/<iş>/README.md kutusunu işaretle. Hiçbiri gerekmiyorsa tek cümleyle neden gerekmediğini söyle ve bitir."
  escaped=$(printf '%s' "$reason" | sed 's/\\/\\\\/g; s/"/\\"/g')
  printf '{"decision":"block","reason":"%s"}' "$escaped"
fi

exit 0
