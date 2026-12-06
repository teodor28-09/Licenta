"""
01 - Lantul de JSON-uri pentru un sample.

Arata cum se ajunge de la un sample (din sample.json) la fisierele de pe disc
si la calibrari, exact pe drumul pe care il face processing.py.

Rulare:  python explorare/01_json_chain.py --index 10
"""
from _setup import base_parser, init, load_dataset, check_index, sample_title
import numpy as np
np.set_printoptions(suppress=True, precision=3)
from pyquaternion import Quaternion


def short(tok):
    return tok[:8] + "…" if tok else "-"


def main():
    args = base_parser(__doc__).parse_args()
    init(args)
    ds = load_dataset(args.split)
    i = check_index(ds, args.index)
    nusc = ds.nusc
    s = ds.samples[i]
    print("\n" + "=" * 90 + f"\n{sample_title(ds, i)}\n" + "=" * 90)

    scene = nusc.get("scene", s["scene_token"])
    log = nusc.get("log", scene["log_token"])
    print(f"\n[scene.json]  {scene['name']}: \"{scene['description']}\" ({scene['nbr_samples']} sample-uri)")
    print(f"[log.json]    masina {log['vehicle']}, {log['date_captured']}, {log['location']}")
    print(f"[sample.json] token={short(s['token'])} timestamp={s['timestamp']} "
          f"prev={short(s['prev'])} next={short(s['next'])}")

    ref = ds._reference_sensor_name(s)
    ref_sd = nusc.get("sample_data", s["data"][ref])
    print(f"\nSenzor de referinta pentru cadrul ego: {ref}  (vezi _reference_sensor_name)")
    print(f"\n{'senzor':<18}{'fisier':<70}{'dt[ms]':>8}{'ego mutat[m]':>14}")
    ref_pose = np.array(nusc.get("ego_pose", ref_sd["ego_pose_token"])["translation"])
    for ch, sd_tok in s["data"].items():
        sd = nusc.get("sample_data", sd_tok)
        pose = nusc.get("ego_pose", sd["ego_pose_token"])
        dt = (sd["timestamp"] - ref_sd["timestamp"]) / 1000
        moved = np.linalg.norm(np.array(pose["translation"]) - ref_pose)
        print(f"{ch:<18}{sd['filename']:<70}{dt:8.1f}{moved:14.2f}")

    print("\n--- Detaliu pentru CAM_FRONT: sample_data -> calibrated_sensor -> sensor, ego_pose ---")
    sd = nusc.get("sample_data", s["data"]["CAM_FRONT"])
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    sensor = nusc.get("sensor", cs["sensor_token"])
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    print(f"[sample_data]       {sd['width']}x{sd['height']} key_frame={sd['is_key_frame']} "
          f"calibrated_sensor={short(sd['calibrated_sensor_token'])} ego_pose={short(sd['ego_pose_token'])}")
    print(f"[sensor]            {sensor['channel']} ({sensor['modality']})")
    print(f"[calibrated_sensor] translation (pe masina, m) = {np.round(cs['translation'], 3)}")
    print(f"                    rotation (quaternion w,x,y,z) = {np.round(cs['rotation'], 3)}")
    look = Quaternion(cs["rotation"]).rotate([0.0, 0.0, 1.0])   # axa optica a camerei (z) exprimata in cadrul masinii
    print(f"                    priveste spre {np.degrees(np.arctan2(look[1], look[0])):.1f} grade (0 = inainte, 90 = stanga)")
    print(f"                    camera_intrinsic K =\n{np.round(np.array(cs['camera_intrinsic']), 1)}")
    print(f"[ego_pose]          masina in lume (m) = {np.round(pose['translation'], 2)}")

    print(f"\n--- Adnotari: {len(s['anns'])} in total ---")
    print(f"{'categorie':<36}{'centru global (m)':<28}{'size w,l,h':<22}{'lidar':>6}{'radar':>6}  vizibilitate")
    for tok in s["anns"][:15]:
        a = nusc.get("sample_annotation", tok)
        vis = nusc.get("visibility", a["visibility_token"])["level"]
        tr = "[" + ", ".join(f"{v:.1f}" for v in a["translation"]) + "]"
        sz = "[" + ", ".join(f"{v:.2f}" for v in a["size"]) + "]"
        print(f"{a['category_name']:<36}{tr:<28}{sz:<22}"
              f"{a['num_lidar_pts']:>6}{a['num_radar_pts']:>6}  {vis}")
    if len(s["anns"]) > 15:
        print(f"... inca {len(s['anns']) - 15}")

    a = nusc.get("sample_annotation", s["anns"][0])
    inst = nusc.get("instance", a["instance_token"])
    print(f"\nPrima adnotare -> instance.json: obiectul apare in {inst['nbr_annotations']} sample-uri; "
          f"viteza calculata de nusc.box_velocity = {np.round(nusc.box_velocity(a['token'])[:2], 2)} m/s (global)")


if __name__ == "__main__":
    main()
