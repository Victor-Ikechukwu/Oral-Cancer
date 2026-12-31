#!/bin/bash
# Resumable download of SMART-OM (CC BY 4.0). Usage: download_smartom.sh <raw dir>
# NDB-UFES must be downloaded by hand in a browser (Mendeley blocks scripts); see README.
O="$1/smartom/SMART-OM.zip"
for i in $(seq 1 20); do curl -sSL -C - --retry 5 -o "$O" https://ndownloader.figshare.com/files/61924579 && break; sleep 5; done
echo "27db67d29be86f4f18ec155b4f0159fe *$O" | md5sum -c -
