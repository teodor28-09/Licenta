"""
05 - RadarBEVNet (model_radar.py ORIGINAL): lista de puncte -> harta BEV (192, 192, 192).

Ruleaza encoderul radar pe tensorul radar al unui sample si arata forma la fiecare pas:
stream 1, stream 2, poarta RCS, scatter max in grid, cele 5 harti explicite, convolutii.

Fara --checkpoint: ponderi aleatorii (formele si golurile din harta sunt aceleasi).
Cu --checkpoint: incarca DOAR ponderile 'radar_encoder.*' din modelul antrenat,
deci vezi si ce a invatat poarta RCS.

Rulare:  python explorare/05_radar_bevnet.py --index 10
         python explorare/05_radar_bevnet.py --index 10 --checkpoint checkpoints/CARMA_map0.4922.pth
"""
from _setup import base_parser, init, load_dataset, check_index, sample_title, OUT_DIR, CARMA_DIR
from pathlib import Path
import numpy as np
import torch

MAP_NAMES = ["occupancy", "rcs", "recency", "speed", "near"]


def load_radar_weights(net, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    sub = {k[len("radar_encoder."):]: v for k, v in state.items() if k.startswith("radar_encoder.")}
    missing, unexpected = net.load_state_dict(sub, strict=False)
    print(f"[checkpoint] {len(sub)} tensori radar_encoder incarcati | lipsa {len(missing)} | in plus {len(unexpected)}"
          f" | epoca {ckpt.get('epoch', '?') if isinstance(ckpt, dict) else '?'}")


def main():
    p = base_parser(__doc__)
    p.add_argument("--checkpoint", default=None)
    args = p.parse_args()
    cfg = init(args)
    ds = load_dataset(args.split)
    i = check_index(ds, args.index)
    print(f"\n{sample_title(ds, i)}\n")

    from model_radar import RadarBEVNet
    torch.manual_seed(0)
    net = RadarBEVNet().eval()
    if args.checkpoint:
        ck = Path(args.checkpoint)
        load_radar_weights(net, ck if ck.is_absolute() else CARMA_DIR / ck)
    else:
        print("[info] ponderi aleatorii (fara --checkpoint)")
    n_params = sum(p.numel() for p in net.parameters())
    print(f"[info] RadarBEVNet are {n_params:,} parametri\n")

    radar = ds[i]["radar"][None]                                   # (1, 3000, 13)
    pts = radar[0][radar[0].abs().sum(1) > 1e-5]
    step = cfg.radar.voxel_size[0]
    xi = ((pts[:, 0] - cfg.data.point_cloud_range[0]) / step).long().clamp(0, cfg.data.bev_h - 1)
    yi = ((pts[:, 1] - cfg.data.point_cloud_range[1]) / step).long().clamp(0, cfg.data.bev_w - 1)
    cells, counts = torch.unique(xi * cfg.data.bev_w + yi, return_counts=True)
    n_cells = cfg.data.bev_h * cfg.data.bev_w
    print(f"1. intrare {tuple(radar.shape)} -> {len(pts)} puncte reale")
    print(f"2. celula BEV = {step:.4f} m; puncte in {len(cells)} celule din {n_cells} "
          f"({100 * len(cells) / n_cells:.2f}%), max {counts.max().item()} puncte/celula")

    with torch.no_grad():
        f1 = net.stream1(pts, xi, yi)
        f2 = net.stream2(pts)
        feat = torch.cat([f1, f2], 1)
        gate = net.bev_encoder.rcs_gate(pts[:, 3:4])
        print(f"3. stream 1 (13 + dx,dy = 15 -> MLP): {tuple(f1.shape)}")
        print(f"4. stream 2 (13 + embedding RCS 64 = 77 -> MLP): {tuple(f2.shape)}")
        print(f"5. concat {tuple(feat.shape)}, poarta RCS {tuple(gate.shape)} cu valori in [{gate.min():.2f}, {gate.max():.2f}]")
        lo, hi = pts[:, 3] < 0, pts[:, 3] > 10
        if lo.any() and hi.any():
            print(f"   poarta medie: RCS<0 -> {gate[lo].mean():.3f} | RCS>10 -> {gate[hi].mean():.3f}"
                  f"{'' if args.checkpoint else '  (aleator, fara checkpoint nu inseamna nimic)'}")

        captured = {}
        h = net.bev_encoder.conv.register_forward_hook(lambda m, inp, out: captured.update(pre=inp[0]))
        out = net(radar)
        h.remove()

    pre = captured["pre"][0]
    learned, maps = pre[:-5], pre[-5:]
    print(f"6. scatter max -> grid {tuple(learned.shape)}: celule nenule "
          f"{100 * (learned.abs().sum(0) > 0).float().mean():.2f}%")
    print(f"7. + 5 harti explicite -> intrare conv {tuple(pre.shape)}")
    for k, name in enumerate(MAP_NAMES):
        same = " (IDENTICA cu occupancy)" if k and torch.equal(maps[k], maps[0]) else ""
        print(f"   {name:<10} nenule {int((maps[k] > 0).sum()):5d}  max {maps[k].max():.3f}{same}")
    print(f"8. 3 x conv 3x3 -> iesire {tuple(out.shape)}  <- asta intra in CAMF")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy.ndimage import maximum_filter
        show = lambda a: a[::-1, ::-1]                          # fata = sus, stanga = stanga
        fig, ax = plt.subplots(1, 5, figsize=(22, 4.8))
        for k, name in enumerate(["occupancy", "rcs", "speed"]):
            idx = MAP_NAMES.index(name)
            ax[k].imshow(show(maximum_filter(maps[idx].numpy(), 3)), cmap="magma", vmin=0)
            ax[k].set_title(f"harta {name} (ingrosat 3x3)")
        ax[3].imshow(show(maximum_filter(learned.abs().amax(0).numpy(), 3)), cmap="magma")
        ax[3].set_title("feature-uri invatate dupa scatter (max pe canale)")
        ax[4].imshow(show(out[0].norm(dim=0).numpy()), cmap="magma")
        ax[4].set_title("iesire dupa 3 conv (norma pe 192 canale)")
        for a_ in ax:
            a_.set_xticks([]); a_.set_yticks([])
        fig.suptitle(f"{sample_title(ds, i)} | {'checkpoint' if args.checkpoint else 'ponderi aleatorii'}")
        out_png = OUT_DIR / f"05_radar_bev_{args.split}_{i}{'_ckpt' if args.checkpoint else ''}.png"
        fig.savefig(out_png, dpi=100, bbox_inches="tight")
        print(f"\nImagine salvata: {out_png}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
