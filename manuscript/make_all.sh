#!/bin/bash
# Rebuild values, both text sources and both Word files. Usage: make_all.sh <python> <python with docx> ; run inside manuscript/
export PYTHONIOENCODING=utf-8; W=$(cygpath -m ..); "$1" make_values.py "$W" | cut -c1-40
cat front.txt intro.txt results_A.txt fig3.txt results_B.txt results_C.txt shortcuts.txt sens.txt discussion.txt methods.txt back.txt > main.txt; cat sup_top.txt sup_rest.txt > sup.txt
M="$W/Objective1_Manuscript_ScientificReports.docx"; U="$W/Objective1_Supplementary_Information.docx"
"$2" build_docx.py "$W" sup.txt "$U" >/dev/null; for f in "main.txt|$M" "sup.txt|$U" "main.txt|$M"; do "$2" build_docx.py "$W" "${f%%|*}" "${f##*|}"; done
