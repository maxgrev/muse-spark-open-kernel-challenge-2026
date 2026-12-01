#!/bin/bash
# export.sh TREE OUT [REV] : git diff -U1 against 297e54fd10, with the "index" header lines dropped and the function
# label after each hunk header's second "@@" dropped (git apply and GNU patch never read it)
git -C "$1" diff -U1 297e54fd10 "${3:-HEAD}" | grep -vE '^index [0-9a-f]{7,}\.\.[0-9a-f]{7,}( [0-7]{6})?$' \
  | sed -E 's/^(@@ -[0-9]+(,[0-9]+)? \+[0-9]+(,[0-9]+)? @@) .*$/\1/' > "$2"
