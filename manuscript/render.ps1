# Render a .docx to PDF with Word for page checks. Usage: render.ps1 <in.docx> <out.pdf>
param($i, $o)
$w = New-Object -ComObject Word.Application; $w.Visible = $false
try { $d = $w.Documents.Open($i, $false, $true); $d.ExportAsFixedFormat($o, 17); "pages $($d.ComputeStatistics(2)) omaths $($d.OMaths.Count)"; $d.Close($false) } finally { $w.Quit() }
