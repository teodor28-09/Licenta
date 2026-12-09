#!/usr/bin/env bash
# Descarcă nuScenes trainval direct în folderul de date, fără să salveze arhivele pe disc.
#
# Folosire:
#   1. pune în hpc/links.txt câte un link pe rând (copiate de pe nuscenes.org, click dreapta -> Copy link):
#        metadata, apoi "Keyframe blobs only" părțile 1..10, apoi "Radar blobs only" părțile 1..10
#      liniile goale și cele care încep cu # sunt ignorate. Linkurile expiră: copiază-le chiar înainte.
#   2. bash hpc/download_nuscenes.sh /local/$USER/nuscenes hpc/links.txt
#
# Fiecare link terminat cu succes e trecut în <dest>/.downloaded, deci la o nouă rulare
# (de ex. după ce au expirat linkurile și ai pus altele noi) le sare pe cele deja făcute.
set -uo pipefail

DEST="${1:?folderul de destinatie, ex: /local/$USER/nuscenes}"
LINKS="${2:?fisierul cu linkuri, ex: hpc/links.txt}"
mkdir -p "$DEST"
DONE="$DEST/.downloaded"
touch "$DONE"

while IFS= read -r url || [[ -n "$url" ]]; do
  url="${url%$'\r'}"                       # dacă fișierul a fost scris pe Windows
  [[ -z "$url" || "$url" == \#* ]] && continue
  name="$(basename "${url%%\?*}")"         # numele arhivei, fără parametrii linkului temporar
  if grep -qxF "$name" "$DONE"; then
    echo "[sar]  $name (deja descărcat)"; continue
  fi
  echo "[start] $name  $(date '+%H:%M:%S')"
  if wget -q --show-progress -O - "$url" | tar -xz -C "$DEST"; then
    echo "$name" >> "$DONE"
    echo "[ok]    $name  $(date '+%H:%M:%S')  | ocupat acum: $(du -sh "$DEST" | cut -f1)"
  else
    echo "[EROARE] $name: linkul a expirat sau s-a întrerupt descărcarea; pune un link nou și rulează din nou"
  fi
done < "$LINKS"

echo
echo "Verificare:"
ls "$DEST"
for d in samples/LIDAR_TOP samples/CAM_FRONT samples/RADAR_FRONT; do
  [[ -d "$DEST/$d" ]] && echo "  $d: $(ls "$DEST/$d" | wc -l) fișiere (trainval complet: ~34149)"
done
df -h "$DEST" | tail -1
