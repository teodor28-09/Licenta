"""
Profesorul cu cameră + LiDAR + radar, construit peste CARMA (varianta A: concatenare).

    lidar_bev (8, 384, 384) ─► LidarBEVEncoder ─► 128 × 192 × 192 ─┐
                                                                   ├─► RangeFusionConcat ─► 192 × 192 × 192 ─► CAMF
    radar (3000, 13) ───────► RadarBEVNet (din CARMA) ─► 192 ─────┘        (la fel ca radarul, deci CAMF nu se schimbă)

Idei de design:
  * Ieșirea fuziunii are tot 192 de canale, deci CAMF, neck și head din CARMA se încarcă neschimbate.
  * RangeFusionConcat întoarce  radar + delta(LiDAR, radar),  cu ultimul strat inițializat cu zero.
    La pornire, profesorul dă EXACT ce dă CARMA; apoi învață treptat să folosească LiDAR-ul.
  * Modulele noi stau în interiorul lui radar_encoder (radar_encoder.lidar_encoder, radar_encoder.range_fusion),
    deci numele greutăților CARMA rămân aceleași și checkpoint-ul se încarcă fără conversie.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import cfg
from common import norm2d
from model_radar import RadarBEVNet
from model_fusion import CARMADet
from lidar_input import LIDAR_BEV_CHANNELS, LIDAR_BEV_SCALE, _env_int

LIDAR_OUT_CHANNELS = _env_int("LIDAR_OUT_CHANNELS", 128)
RANGE_FUSION_HIDDEN = _env_int("RANGE_FUSION_HIDDEN", 256)


def conv_bn_relu(cin, cout, k=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride=stride, padding=k // 2, bias=False),
        norm2d(cout),
        nn.ReLU(inplace=True),
    )


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = conv_bn_relu(ch, ch)
        self.c2 = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False), norm2d(ch))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.c2(self.c1(x)))


class LidarBEVEncoder(nn.Module):
    """Imaginea BEV LiDAR (C, 384, 384) -> feature-uri (128, 192, 192). CNN mic, antrenat de la zero."""

    def __init__(self, in_ch=LIDAR_BEV_CHANNELS, out_ch=LIDAR_OUT_CHANNELS, scale=LIDAR_BEV_SCALE):
        super().__init__()
        self.stem = conv_bn_relu(in_ch, 32)
        # la scale=2, convoluția cu pas 2 aduce grila fină înapoi la 192×192
        self.down = conv_bn_relu(32, 64, stride=2 if scale == 2 else 1)
        self.blocks = nn.Sequential(ResBlock(64), ResBlock(64))
        self.out = conv_bn_relu(64, out_ch)

    def forward(self, x):
        x = self.out(self.blocks(self.down(self.stem(x))))
        H, W = int(cfg.data.bev_h), int(cfg.data.bev_w)
        if x.shape[-2:] != (H, W):
            x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        return x


class RangeFusionConcat(nn.Module):
    """Varianta A: concat(LiDAR, radar) -> 2 conv -> delta; ieșire = radar + delta."""

    def __init__(self, lidar_ch=LIDAR_OUT_CHANNELS, radar_ch=None, hidden=RANGE_FUSION_HIDDEN):
        super().__init__()
        radar_ch = int(cfg.radar.out_channels) if radar_ch is None else int(radar_ch)
        self.fuse = nn.Sequential(conv_bn_relu(lidar_ch + radar_ch, hidden),
                                  conv_bn_relu(hidden, hidden))
        self.delta = nn.Conv2d(hidden, radar_ch, 1)
        nn.init.zeros_(self.delta.weight)   # la start: ieșire = radar, adică exact CARMA
        nn.init.zeros_(self.delta.bias)

    def forward(self, lidar_bev, radar_bev):
        x = torch.cat([lidar_bev.to(radar_bev.dtype), radar_bev], dim=1)
        return radar_bev + self.delta(self.fuse(x))


class RadarLidarBEVNet(RadarBEVNet):
    """RadarBEVNet din CARMA + ramura LiDAR. Fără LiDAR setat, se comportă identic cu RadarBEVNet."""

    def __init__(self):
        super().__init__()
        self.lidar_encoder = LidarBEVEncoder()
        self.range_fusion = RangeFusionConcat()
        self._lidar_bev = None

    def set_lidar(self, lidar_bev):
        self._lidar_bev = lidar_bev

    def forward(self, radar_points):
        rad = super().forward(radar_points)
        if self._lidar_bev is None:
            return rad
        lid = self.lidar_encoder(self._lidar_bev.to(device=rad.device))
        return self.range_fusion(lid, rad)


class CARMATeacher(CARMADet):
    """CARMA cu LiDAR ca intrare. Aceeași ieșire ca CARMADet; în plus primește lidar_bev."""

    def __init__(self):
        super().__init__()
        self.radar_encoder = RadarLidarBEVNet()

    def forward(self, imgs, cam2ego, intrinsics, radar, return_aux: bool = False, lidar_bev=None):
        self.radar_encoder.set_lidar(lidar_bev)
        try:
            return super().forward(imgs, cam2ego, intrinsics, radar, return_aux=return_aux)
        finally:
            self.radar_encoder.set_lidar(None)
