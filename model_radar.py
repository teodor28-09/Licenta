import torch
import torch.nn as nn
from config import cfg
from common import norm2d as _norm2d


# -----------------------------------------------------------------------------
# Name: PointMLP
# Type: Class
# Description: Embeds per-radar-point features before pillar aggregation and BEV scattering.
# -----------------------------------------------------------------------------
class PointMLP(nn.Module):

    # -----------------------------------------------------------------------------
    # Name: PointMLP.__init__
    # Type: Method
    # Description: Initializes PointMLP with the layers, buffers, or state needed by radar branch that encodes point features and scatters them into a BEV map.
    # -----------------------------------------------------------------------------
    def __init__(self, in_features, channels):
        super().__init__()
        layers = []
        prev = in_features
        for c in channels:
            layers += [nn.Linear(prev, c), nn.ReLU(inplace=True)]
            prev = c
        self.net = nn.Sequential(*layers)
        self.out_channels = channels[-1]

    # -----------------------------------------------------------------------------
    # Name: PointMLP.forward
    # Type: Method
    # Description: Runs PointMLP on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, x):
        return self.net(x)


# -----------------------------------------------------------------------------
# Name: Stream1
# Type: Class
# Description: Encodes radar spatial offsets inside BEV pillars for PointPillar-style geometry features.
# -----------------------------------------------------------------------------
class Stream1(nn.Module):


    # -----------------------------------------------------------------------------
    # Name: Stream1.__init__
    # Type: Method
    # Description: Initializes Stream1 with the layers, buffers, or state needed by radar branch that encodes point features and scatters them into a BEV map.
    # -----------------------------------------------------------------------------
    def __init__(self):
        super().__init__()
        rc = cfg.radar
        in_f = rc.in_features + 2
        self.mlp = PointMLP(in_f, rc.stream1_channels)
        self.out_channels = rc.stream1_channels[-1]

    # -----------------------------------------------------------------------------
    # Name: Stream1.forward
    # Type: Method
    # Description: Runs Stream1 on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, pts, pillar_xi, pillar_yi):

        rc = cfg.radar
        cx = pillar_xi.float() * rc.voxel_size[0] + cfg.data.point_cloud_range[0] + rc.voxel_size[0] / 2
        cy = pillar_yi.float() * rc.voxel_size[1] + cfg.data.point_cloud_range[1] + rc.voxel_size[1] / 2
        dx = pts[:, 0] - cx
        dy = pts[:, 1] - cy
        x = torch.cat([pts, dx.unsqueeze(1), dy.unsqueeze(1)], dim=1)
        return self.mlp(x)


# -----------------------------------------------------------------------------
# Name: Stream2
# Type: Class
# Description: Encodes radar RCS, velocity, and temporal attributes for dynamic-object cues.
# -----------------------------------------------------------------------------
class Stream2(nn.Module):


    # -----------------------------------------------------------------------------
    # Name: Stream2.__init__
    # Type: Method
    # Description: Initializes Stream2 with the layers, buffers, or state needed by radar branch that encodes point features and scatters them into a BEV map.
    # -----------------------------------------------------------------------------
    def __init__(self):
        super().__init__()
        rc = cfg.radar
        self.rcs_embed = nn.Sequential(
            nn.Linear(1, rc.rcs_embed_channels),
            nn.ReLU(inplace=True),
            nn.Linear(rc.rcs_embed_channels, rc.rcs_embed_channels),
            nn.ReLU(inplace=True),
        )
        self.mlp = PointMLP(rc.in_features + rc.rcs_embed_channels, rc.stream2_channels)
        self.out_channels = rc.stream2_channels[-1]

    # -----------------------------------------------------------------------------
    # Name: Stream2.forward
    # Type: Method
    # Description: Runs Stream2 on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, pts):

        rcs_feat = self.rcs_embed(pts[:, 3:4])
        x = torch.cat([pts, rcs_feat], dim=1)
        return self.mlp(x)


# -----------------------------------------------------------------------------
# Name: RCSAwareBEVEncoder
# Type: Class
# Description: Scatters gated radar point features and explicit radar maps into a dense BEV feature map.
# -----------------------------------------------------------------------------
class RCSAwareBEVEncoder(nn.Module):


    # -----------------------------------------------------------------------------
    # Name: RCSAwareBEVEncoder.__init__
    # Type: Method
    # Description: Initializes RCSAwareBEVEncoder with the layers, buffers, or state needed by radar branch that encodes point features and scatters them into a BEV map.
    # -----------------------------------------------------------------------------
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.rcs_gate = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, in_channels),
            nn.Sigmoid(),
        )

        self.use_explicit_dynamic_maps = bool(getattr(cfg.radar, 'use_explicit_dynamic_maps', True))

        self.map_channels = 5 if self.use_explicit_dynamic_maps else 2
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + self.map_channels, out_channels, 3, padding=1),
            _norm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            _norm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            _norm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    # -----------------------------------------------------------------------------
    # Name: RCSAwareBEVEncoder.forward
    # Type: Method
    # Description: Runs RCSAwareBEVEncoder on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, feat, pts, pillar_flat_idx, bev_h, bev_w, B: int):


        pillar_flat_idx = pillar_flat_idx.long()
        scatter_dtype = feat.dtype
        num_cells_total = B * bev_h * bev_w
        C = feat.shape[1]

        gate = self.rcs_gate(pts[:, 3:4].to(dtype=scatter_dtype))
        feat = (feat * gate).contiguous()
        feat = feat.clamp(-100.0, 100.0)


        bev_flat = torch.full(
            (num_cells_total, C), -1e4,
            device=feat.device, dtype=scatter_dtype,
        )
        bev_flat.scatter_reduce_(
            0,
            pillar_flat_idx.unsqueeze(1).expand(-1, C),
            feat,
            reduce='amax',
            include_self=True,
        )
        bev_flat = bev_flat.clamp(min=0.0)
        bev = bev_flat.T.reshape(1, C, B * bev_h, bev_w)
        bev = bev_flat.reshape(B, bev_h * bev_w, C).permute(0, 2, 1).reshape(B, C, bev_h, bev_w)

        # -----------------------------------------------------------------------------
        # Name: RCSAwareBEVEncoder.forward._scatter_map_batch
        # Type: Method
        # Description: Scatters map batch for radar branch that encodes point features and scatters them into a BEV map.
        # -----------------------------------------------------------------------------
        def _scatter_map_batch(values):
            flat = torch.zeros(num_cells_total, device=feat.device, dtype=scatter_dtype)
            flat.scatter_reduce_(0, pillar_flat_idx, values, reduce='amax', include_self=True)
            return flat.reshape(B, 1, bev_h, bev_w)

        ones = torch.ones(pillar_flat_idx.shape, device=feat.device, dtype=scatter_dtype)
        occ = _scatter_map_batch(ones)

        rcs_score = torch.sigmoid(pts[:, 3].to(dtype=scatter_dtype) / 10.0)
        rcs_map = _scatter_map_batch(rcs_score)

        maps = [occ, rcs_map]

        if self.use_explicit_dynamic_maps and pts.shape[1] >= 9:
            dist_norm = pts[:, 6].to(dtype=scatter_dtype).clamp(0.0, 1.0)
            speed_norm = pts[:, 7].to(dtype=scatter_dtype).clamp(0.0, 1.0)
            time_norm = pts[:, 8].to(dtype=scatter_dtype).clamp(0.0, 1.0)
            recency_score = (1.0 - time_norm).clamp(0.0, 1.0)
            near_score = (1.0 - dist_norm).clamp(0.0, 1.0)
            maps.extend([
                _scatter_map_batch(recency_score),
                _scatter_map_batch(speed_norm),
                _scatter_map_batch(near_score),
            ])

        bev = torch.cat([bev] + maps, dim=1).contiguous()

        return self.conv(bev)


# -----------------------------------------------------------------------------
# Name: RadarBEVNet
# Type: Class
# Description: Builds the full radar BEV representation consumed by the fusion module.
# -----------------------------------------------------------------------------
class RadarBEVNet(nn.Module):

    # -----------------------------------------------------------------------------
    # Name: RadarBEVNet.__init__
    # Type: Method
    # Description: Initializes RadarBEVNet with the layers, buffers, or state needed by radar branch that encodes point features and scatters them into a BEV map.
    # -----------------------------------------------------------------------------
    def __init__(self):
        super().__init__()
        rc = cfg.radar
        self.voxel_size = rc.voxel_size
        self.pc_range   = cfg.data.point_cloud_range
        self.bev_h      = cfg.data.bev_h
        self.bev_w      = cfg.data.bev_w

        self.stream1 = Stream1()
        self.stream2 = Stream2()

        fused_ch = rc.stream1_channels[-1] + rc.stream2_channels[-1]
        self.bev_encoder = RCSAwareBEVEncoder(fused_ch, rc.out_channels)

    # -----------------------------------------------------------------------------
    # Name: RadarBEVNet.forward
    # Type: Method
    # Description: Runs RadarBEVNet on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, radar_points):


        B = radar_points.shape[0]
        device = radar_points.device

        all_pts_list = []
        all_xi_list = []
        all_yi_list = []
        all_flat_idx_list = []
        cells_per_sample = self.bev_h * self.bev_w

        for b in range(B):
            pts = radar_points[b]
            mask = pts.abs().sum(dim=1) > 1e-5
            pts_b = pts[mask]
            if pts_b.shape[0] == 0:
                continue

            xi = ((pts_b[:, 0] - self.pc_range[0]) / self.voxel_size[0]).long().clamp(0, self.bev_h - 1)
            yi = ((pts_b[:, 1] - self.pc_range[1]) / self.voxel_size[1]).long().clamp(0, self.bev_w - 1)

            flat_idx = b * cells_per_sample + xi * self.bev_w + yi

            all_pts_list.append(pts_b)
            all_xi_list.append(xi)
            all_yi_list.append(yi)
            all_flat_idx_list.append(flat_idx)

        if not all_pts_list:

            return torch.zeros(B, cfg.radar.out_channels, self.bev_h, self.bev_w, device=device)


        all_pts = torch.cat(all_pts_list, dim=0)
        all_xi  = torch.cat(all_xi_list,  dim=0)
        all_yi  = torch.cat(all_yi_list,  dim=0)
        all_flat_idx = torch.cat(all_flat_idx_list, dim=0)

        f1 = self.stream1(all_pts, all_xi, all_yi)
        f2 = self.stream2(all_pts)
        feat = torch.cat([f1, f2], dim=1)

        bev = self.bev_encoder(feat, all_pts, all_flat_idx, self.bev_h, self.bev_w, B)
        return bev
