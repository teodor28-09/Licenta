# Explorare CARMA: ce intră în model și cum se procesează

Scripturi mici care refolosesc codul original din `CARMA_setup` (`processing.py`,
`model_radar.py`, `visualize.py`) și arată fiecare pas al procesării pe un sample real.

## Rulare

Din folderul `CARMA_setup`, cu mediul virtual al proiectului activ:

```
.venv\Scripts\activate
python explorare\01_json_chain.py --index 10
```

Opțiuni comune tuturor scripturilor:

| Opțiune | Implicit | Ce face |
|---|---|---|
| `--index N` | 10 | al câtelea sample din split |
| `--split` | `val` | `val` (81 sample-uri în mini) sau `train` (323) |
| `--data-root` | `data\nuscenes\v1.0-mini` | folderul cu dataset-ul |
| `--version` | `v1.0-mini` | versiunea nuScenes |

Imaginile se salvează în `explorare\output\`.

## Scripturile, în ordinea recomandată

| Script | Ce vezi |
|---|---|
| `00_check_dataset.py` | **rulează-l primul**: verifică dacă fiecare fișier cerut de `sample_data.json` există pe disc și câte sample-uri ar avea radarul gol |
| `01_json_chain.py` | lanțul de JSON-uri pentru un sample: scene, sample, sample_data, calibrări, ego_pose, adnotări, diferențele de timp dintre senzori |
| `02_dataset_item.py` | dicționarul complet întors de `NuScenesDataset.__getitem__`: forme, min/max și ce e fiecare cheie |
| `03_camera_steps.py` | o cameră pas cu pas (JPEG, resize, /255, normalizare, CHW), K scalat, cam2ego, radar proiectat în imagine. Opțiuni: `--cam CAM_BACK`, `--pixel 160 448` |
| `04_radar_steps.py` | radarul pas cu pas (.pcd, filtre, cadrul ego, cele 13 feature-uri, padding) și comparația cu codul original. Opțiuni: `--sweeps 6`, `--no-align` |
| `05_radar_bevnet.py` | `RadarBEVNet` pe un sample: formele la fiecare pas și cele 5 hărți. Cu `--checkpoint checkpoints\CARMA_map0.4922.pth` încarcă ponderile radar antrenate |
| `06_targets.py` | cum devine o adnotare heatmap + 10 numere de regresie, și decodarea înapoi. Opțiune: `--object pedestrian` |
| `07_teacher_check.py` | profesorul cu LiDAR: cele 8 canale `lidar_bev`, statistici de înălțime/intensitate și verificarea că pornește identic cu CARMA |
| `08_lidar_slices_real.py` | feliile de înălțime pe norul LiDAR real: vedere laterală + de sus colorate pe felii, feliile din `lidar_bev` cu cutiile GT, zoom pe pietoni și % felii aprinse pe clasă. Opțiuni: `--sweeps 5` (adună 5 cadre LiDAR și compară cu 1), `--range 25`, `--corridor 10`, `--zoom-class car`, `--thin` |

Scripturile 03 și 04 refac de mână procesarea și o compară cu tensorul produs de
`NuScenesDataset`. Diferența afișată trebuie să fie ~0. Dacă nu e, înseamnă că s-a schimbat
codul din `processing.py`.

## Detalii de știut

- `_setup.py` setează variabilele de mediu (profilul `trainval` și calea spre dataset) **înainte**
  de `import config`. Ordinea contează: `config.py` citește mediul în momentul importului.
- `--split train` încarcă și țintele auxiliare din LiDAR, deci e mai lent. Pe `val`, ele sunt goale.
- Prima rulare pe un split creează cache-ul `data\nuscenes\v1.0-mini\_cache\valid_samples_*.pkl`.

## Unelte deja existente în repo

- `save_random_sample_visualizations.py`: rulează modelul complet cu checkpoint-ul și desenează
  predicțiile față de GT (BEV + cele 6 camere). Pe mini, de exemplu:
  ```
  python save_random_sample_visualizations.py --data-root data\nuscenes\v1.0-mini --version v1.0-mini ^
      --split val --num-samples 3 --required-detection-accuracy 0 --min-ground-truth-objects 1 --device cpu
  ```
  Implicit, scriptul păstrează doar sample-urile cu ≥ 7 obiecte detectate în proporție de ≥ 90%,
  de aceea sunt relaxate filtrele. Pe CPU merge încet. Cu GPU, folosește `--device cuda`.
- `lidar_visualization.py`: funcții pentru LiDAR văzut de sus și proiectat pe camere
  (`save_lidar_debug_views(nusc, sample, out_dir, prefix)`).
