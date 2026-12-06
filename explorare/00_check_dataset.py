"""
00 - Verifica daca dataset-ul e complet, INAINTE de orice altceva.

Pentru fiecare senzor numara cate fisiere keyframe asteapta sample_data.json
si cate exista efectiv pe disc. Raporteaza si cate sample-uri ar avea radarul gol.

De ce conteaza: processing.py sare peste un radar care nu se poate citi (try/except)
si nu verifica fisierele radar la filtrare -> un sample poate ajunge in model cu
radarul complet gol, fara niciun mesaj.

Rulare:  python explorare/00_check_dataset.py
         python explorare/00_check_dataset.py --sweeps      (verifica si folderul sweeps/)
"""
from _setup import base_parser, DEFAULT_DATA_ROOT
import json
import os
from collections import defaultdict
from pathlib import Path


def main():
    p = base_parser(__doc__)
    p.add_argument("--sweeps", action="store_true", help="verifica si cadrele din sweeps/")
    p.add_argument("--show", type=int, default=3, help="cate exemple de fisiere lipsa sa afiseze per senzor")
    args = p.parse_args()
    root = Path(args.data_root)
    meta = root / args.version
    if not meta.is_dir():
        raise SystemExit(f"Nu gasesc metadatele in {meta}")

    sample_data = json.load(open(meta / "sample_data.json"))
    expected, missing = defaultdict(int), defaultdict(list)
    sample_missing_radar = defaultdict(set)
    for sd in sample_data:
        if not sd["is_key_frame"] and not args.sweeps:
            continue
        sensor = sd["filename"].split("/")[1]
        key = ("samples/" if sd["is_key_frame"] else "sweeps/") + sensor
        expected[key] += 1
        if not os.path.isfile(root / sd["filename"]):
            missing[key].append(sd["filename"])
            if sd["is_key_frame"] and sensor.startswith("RADAR"):
                sample_missing_radar[sd["sample_token"]].add(sensor)

    print(f"Dataset: {root} ({args.version})\n")
    print(f"{'folder':<32}{'asteptate':>10}{'pe disc':>10}{'lipsa':>8}")
    total_missing = 0
    for key in sorted(expected):
        n_miss = len(missing[key])
        total_missing += n_miss
        flag = "" if n_miss == 0 else "   <-- INCOMPLET"
        print(f"{key:<32}{expected[key]:>10}{expected[key] - n_miss:>10}{n_miss:>8}{flag}")
    for key in sorted(missing):
        for f in missing[key][:args.show]:
            print(f"   lipsa: {f}")

    n_samples = len(json.load(open(meta / "sample.json")))
    all_radar_gone = sum(1 for s in sample_missing_radar.values() if len(s) == 5)
    print(f"\nSample-uri cu cel putin un radar lipsa: {len(sample_missing_radar)} din {n_samples}")
    print(f"Sample-uri cu TOATE cele 5 radare lipsa (radar gol in model): {all_radar_gone}")
    if total_missing == 0:
        print("\nOK: toate fisierele asteptate exista.")
    else:
        print(f"\nATENTIE: lipsesc {total_missing} fisiere. Recopiaza folderele marcate, "
              f"apoi sterge {root / '_cache'} ca lista de sample-uri valide sa fie refacuta.")


if __name__ == "__main__":
    main()
