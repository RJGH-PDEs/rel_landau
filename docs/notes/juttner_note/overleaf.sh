#!/bin/bash
# Keeps the Overleaf copy of the note in step with this folder, which holds the master copy.
#   ./overleaf.sh status   what is new on each side
#   ./overleaf.sh push     send the committed note.tex and note.bib; stops if Overleaf has edits that are not here
#   ./overleaf.sh pull     merge the edits made on Overleaf into note.tex and note.bib, to review and commit
# note.tex is called main.tex on Overleaf. Other files there are left alone. Comments on Overleaf do not travel through git.
# The clone of the Overleaf project is outside this repo; its ref refs/synced marks the last version of Overleaf known here.
set -euo pipefail
cd "$(dirname "$0")"
CLONE=${OVERLEAF_CLONE:-$HOME/Documents/Research/Latex/juttner_note_overleaf}
PAIRS="note.tex:main.tex note.bib:note.bib"          # here:Overleaf
o() { git -C "$CLONE" "$@"; }
die() { echo "$*" >&2; exit 1; }

[ -d "$CLONE/.git" ] || die "No clone of the Overleaf project in $CLONE (git clone https://git@git.overleaf.com/PROJECT_ID there)."
[ -z "$(o status --porcelain)" ] || die "The clone $CLONE has local changes. Nobody should edit it: look at them first."
export GIT_TERMINAL_PROMPT=0
o fetch -q origin || die "Could not reach Overleaf (network, or the token expired: they last one year)."
REMOTE=$(o rev-parse '@{upstream}')
o rev-parse -q --verify refs/synced >/dev/null || o update-ref refs/synced "$REMOTE"      # first run

edits() { ! o diff --quiet refs/synced "$REMOTE" -- main.tex note.bib; }
clean() { [ -z "$(git status --porcelain -- note.tex note.bib)" ] || die "note.tex or note.bib has uncommitted changes: commit them first."; }

case "${1:-status}" in
status)
    if edits; then echo "Overleaf has edits that are not here (pull):"; o --no-pager diff --stat refs/synced "$REMOTE" -- main.tex note.bib
    else echo "No new edits on Overleaf."; fi
    for p in $PAIRS; do
        o show "$REMOTE:${p#*:}" 2>/dev/null | cmp -s - "${p%%:*}" && echo "${p%%:*}: same on both sides" || echo "${p%%:*}: different"
    done ;;
push)
    clean
    edits && die "Overleaf has edits that are not here. Nothing was sent. Run: $0 pull"
    o reset -q --hard "$REMOTE"
    for p in $PAIRS; do cp "${p%%:*}" "$CLONE/${p#*:}"; done
    o add main.tex note.bib
    if o diff --cached --quiet; then echo "Overleaf is already up to date."; exit; fi
    o commit -q -m "Note, version $(git rev-parse --short HEAD)"
    if ! o push -q origin "HEAD:$(o rev-parse --abbrev-ref '@{upstream}' | sed 's#^origin/##')"; then
        o reset -q --hard "$REMOTE"; die "Overleaf refused the push (somebody editing right now?). Nothing was sent. Try again."
    fi
    o update-ref refs/synced HEAD
    echo "Sent to Overleaf: version $(git rev-parse --short HEAD)." ;;
pull)
    clean
    edits || { echo "No new edits on Overleaf."; exit; }
    tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT; conflict=
    for p in $PAIRS; do                              # all the files are read before any is changed
        for v in refs/synced "$REMOTE"; do
            o cat-file -e "$v:${p#*:}" 2>/dev/null || die "${p#*:} is missing on Overleaf (renamed or deleted?). Nothing was changed."
        done
        o show "refs/synced:${p#*:}" > "$tmp/base.${p%%:*}"; o show "$REMOTE:${p#*:}" > "$tmp/theirs.${p%%:*}"
    done
    for p in $PAIRS; do f=${p%%:*}
        git merge-file -L here -L before -L Overleaf "$f" "$tmp/base.$f" "$tmp/theirs.$f" || conflict="$conflict $f"
    done
    o reset -q --hard "$REMOTE"; o update-ref refs/synced "$REMOTE"
    git --no-pager diff --stat -- note.tex note.bib
    [ -z "$conflict" ] || die "Both sides changed the same lines in:$conflict. Fix the <<<<<<< marks, then commit and push."
    echo "Merged. Review with git diff, commit, then: $0 push" ;;
*) die "Usage: $0 [status|push|pull]" ;;
esac
