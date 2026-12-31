#!/bin/bash
# Rebuild the version 2 values and both Word files. Usage: make_all_v2.sh <python> <python with docx> ; run inside manuscript/
export PYTHONIOENCODING=utf-8; W=$(cygpath -m ..); "$1" make_values_v2.py "$W" | tail -1; cd v2
cat front.txt intro.txt results_A.txt fig3.txt results_B.txt results_C.txt shortcuts.txt sens.txt published.txt lit.txt ablation.txt explain.txt discussion.txt methods.txt back.txt > ../main_v2.txt; cp sup_body.txt ../sup_v2.txt; cd ..
M="$W/Objective1_Manuscript_ScientificReports_v2.docx"; U="$W/Objective1_Supplementary_Information_v2.docx"
"$2" build_docx_v2.py "$W" sup_v2.txt "$U" >/dev/null; for f in "main_v2.txt|$M" "sup_v2.txt|$U" "main_v2.txt|$M"; do "$2" build_docx_v2.py "$W" "${f%%|*}" "${f##*|}"; done
