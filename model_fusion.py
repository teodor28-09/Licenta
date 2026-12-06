import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import cfg
from common import norm2d as _norm2d
from model_camera import CameraEncoder
from model_radar import RadarBEVNet
from lidar_aux import (
    LidarAuxHead, CameraLidarFocusHead,
    has_lidar_aux_enabled, has_camera_lidar_focus_enabled,
    has_depth_aux_enabled,
)


# -----------------------------------------------------------------------------
# Name: DeformableAlignmentModule
# Type: Class
# Description: Learns a small residual alignment between camera and radar BEV features before fusion.
# -----------------------------------------------------------------------------
class DeformableAlignmentModule(nn.Module):


    # -----------------------------------------------------------------------------
    # Name: DeformableAlignmentModule.__init__
    # Type: Method
    # Description: Initializes DeformableAlignmentModule with the layers, buffers, or state needed by camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def __init__(self, channels: int, num_points: int = 4):
        super().__init__()
        self.channels = int(channels)
        self.num_points = int(num_points)
        self.max_offset = float(getattr(cfg.fusion, 'deformable_align_max_offset', 2.0))

        self.offset_weight_conv = nn.Conv2d(
            self.channels,
            self.num_points * 3,
            kernel_size=3,
            padding=1,
        )
        nn.init.constant_(self.offset_weight_conv.weight, 0.0)
        nn.init.constant_(self.offset_weight_conv.bias, 0.0)

        self.output_proj = nn.Conv2d(self.channels, self.channels, kernel_size=1)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)
        with torch.no_grad():
            for c in range(self.channels):
                self.output_proj.weight[c, c, 0, 0] = 1.0


        self.alpha = nn.Parameter(torch.tensor(-4.0))

    # -----------------------------------------------------------------------------
    # Name: DeformableAlignmentModule.forward
    # Type: Method
    # Description: Runs DeformableAlignmentModule on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, target_bev: torch.Tensor, source_bev: torch.Tensor) -> torch.Tensor:
        B, C, H, W = target_bev.shape
        if source_bev.shape[-2:] != (H, W):
            source_bev = F.interpolate(source_bev, size=(H, W), mode='bilinear', align_corners=False)

        out = self.offset_weight_conv(target_bev)
        offsets = out[:, :self.num_points * 2, :, :]
        attention_logits = out[:, self.num_points * 2:, :, :]
        offsets = torch.tanh(offsets) * self.max_offset
        attention_weights = F.softmax(attention_logits.float(), dim=1).to(dtype=source_bev.dtype)

        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, H, device=target_bev.device, dtype=torch.float32),
            torch.linspace(-1.0, 1.0, W, device=target_bev.device, dtype=torch.float32),
            indexing='ij',
        )
        base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
        fused = torch.zeros_like(source_bev)

        for i in range(self.num_points):
            offset_i = offsets[:, i * 2:(i + 1) * 2, :, :].float()
            offset_norm = torch.stack([
                2.0 * offset_i[:, 0, :, :] / max(float(W - 1), 1.0),
                2.0 * offset_i[:, 1, :, :] / max(float(H - 1), 1.0),
            ], dim=-1)
            sampling_grid = (base_grid + offset_norm).clamp(-1.0, 1.0)
            sampled_feat = F.grid_sample(
                source_bev,
                sampling_grid,
                mode='bilinear',
                padding_mode='border',
                align_corners=True,
            ).to(dtype=source_bev.dtype)
            fused = fused + sampled_feat * attention_weights[:, i:i + 1, :, :]

        projected = self.output_proj(fused)
        a = torch.sigmoid(self.alpha).to(dtype=source_bev.dtype)
        return source_bev + a * (projected - source_bev)


# -----------------------------------------------------------------------------
# Name: _valid_attention_heads
# Type: Function
# Description: Handles valid attention heads as an internal helper for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
# -----------------------------------------------------------------------------
def _valid_attention_heads(channels: int, requested: int) -> int:

    channels = int(max(1, channels))
    requested = int(max(1, requested))
    candidates = [requested, 8, 6, 5, 4, 3, 2, 1]
    for h in candidates:
        if h <= channels and channels % h == 0:
            return int(h)
    return 1


# -----------------------------------------------------------------------------
# Name: WindowBEVTransformerLayer
# Type: Class
# Description: Applies local window self-attention on BEV tokens without the cost of global attention.
# -----------------------------------------------------------------------------
class WindowBEVTransformerLayer(nn.Module):


    # -----------------------------------------------------------------------------
    # Name: WindowBEVTransformerLayer.__init__
    # Type: Method
    # Description: Initializes WindowBEVTransformerLayer with the layers, buffers, or state needed by camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def __init__(
        self,
        channels: int,
        window_size: int = 8,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.05,
        init_alpha: float = -4.0,
    ):
        super().__init__()
        self.channels = int(channels)
        self.window_size = int(max(2, window_size))
        self.num_heads = _valid_attention_heads(self.channels, num_heads)

        hidden = int(max(self.channels, round(self.channels * float(mlp_ratio))))
        self.norm1 = nn.LayerNorm(self.channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=self.channels,
            num_heads=self.num_heads,
            dropout=float(dropout),
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(self.channels)
        self.ffn = nn.Sequential(
            nn.Linear(self.channels, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)) if float(dropout) > 0 else nn.Identity(),
            nn.Linear(hidden, self.channels),
            nn.Dropout(float(dropout)) if float(dropout) > 0 else nn.Identity(),
        )
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))

    # -----------------------------------------------------------------------------
    # Name: WindowBEVTransformerLayer._partition_windows
    # Type: Method
    # Description: Handles partition windows as an internal helper for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def _partition_windows(self, x: torch.Tensor):

        B, C, H, W = x.shape
        ws = int(min(self.window_size, H, W))
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        Hp, Wp = H + pad_h, W + pad_w
        x_hw = x.permute(0, 2, 3, 1).contiguous()
        windows = (
            x_hw.view(B, Hp // ws, ws, Wp // ws, ws, C)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(B * (Hp // ws) * (Wp // ws), ws * ws, C)
        )
        return windows, (B, C, H, W, Hp, Wp, ws)

    # -----------------------------------------------------------------------------
    # Name: WindowBEVTransformerLayer._merge_windows
    # Type: Method
    # Description: Merges windows for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    @staticmethod
    def _merge_windows(windows: torch.Tensor, meta):
        B, C, H, W, Hp, Wp, ws = meta
        x = (
            windows.view(B, Hp // ws, Wp // ws, ws, ws, C)
                   .permute(0, 5, 1, 3, 2, 4)
                   .reshape(B, C, Hp, Wp)
        )
        return x[:, :, :H, :W].contiguous()

    # -----------------------------------------------------------------------------
    # Name: WindowBEVTransformerLayer.forward
    # Type: Method
    # Description: Runs WindowBEVTransformerLayer on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            return x
        x_dtype = x.dtype
        windows, meta = self._partition_windows(x)


        tokens = windows.float()
        q = self.norm1(tokens)
        attn_out, _ = self.attn(q, q, q, need_weights=False)
        a = torch.sigmoid(self.alpha)
        tokens = tokens + a * attn_out
        tokens = tokens + a * self.ffn(self.norm2(tokens))

        out = self._merge_windows(tokens.to(dtype=x_dtype), meta)
        return torch.nan_to_num(out, nan=0.0, posinf=100.0, neginf=-100.0).clamp(-100.0, 100.0)


# -----------------------------------------------------------------------------
# Name: LightBEVTransformerBlock
# Type: Class
# Description: Stacks lightweight BEV transformer layers to add spatial context to camera or fused BEV maps.
# -----------------------------------------------------------------------------
class LightBEVTransformerBlock(nn.Module):


    # -----------------------------------------------------------------------------
    # Name: LightBEVTransformerBlock.__init__
    # Type: Method
    # Description: Initializes LightBEVTransformerBlock with the layers, buffers, or state needed by camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def __init__(
        self,
        channels: int,
        enabled: bool = True,
        num_layers: int = 1,
        window_size: int = 8,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.05,
        init_alpha: float = -4.0,
    ):
        super().__init__()
        self.enabled = bool(enabled) and int(num_layers) > 0
        self.layers = nn.ModuleList([
            WindowBEVTransformerLayer(
                channels=int(channels),
                window_size=int(window_size),
                num_heads=int(num_heads),
                mlp_ratio=float(mlp_ratio),
                dropout=float(dropout),
                init_alpha=float(init_alpha),
            )
            for _ in range(max(0, int(num_layers)))
        ]) if self.enabled else nn.ModuleList()

    # -----------------------------------------------------------------------------
    # Name: LightBEVTransformerBlock.forward
    # Type: Method
    # Description: Runs LightBEVTransformerBlock on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled or not self.layers:
            return x
        for layer in self.layers:
            x = layer(x)
        return x


# -----------------------------------------------------------------------------
# Name: CAMF
# Type: Class
# Description: Fuses camera and radar BEV features bidirectionally so each modality can correct the other.
# -----------------------------------------------------------------------------
class CAMF(nn.Module):


    # -----------------------------------------------------------------------------
    # Name: CAMF.__init__
    # Type: Method
    # Description: Initializes CAMF with the layers, buffers, or state needed by camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def __init__(self):
        super().__init__()
        fc = cfg.fusion
        C = fc.out_channels
        self.attn_downsample = max(1, int(getattr(fc, 'attn_downsample', 1)))

        self.cam_proj = nn.Conv2d(fc.camera_channels, C, 1)
        self.rad_proj = nn.Conv2d(fc.radar_channels, C, 1)


        _num_align_pts = int(getattr(fc, 'deformable_align_points', 4))
        self.radar_aligner  = DeformableAlignmentModule(channels=C, num_points=_num_align_pts)
        self.camera_aligner = DeformableAlignmentModule(channels=C, num_points=_num_align_pts)

        self.use_bev_coordconv   = bool(getattr(fc, 'use_bev_coordconv',    True))
        self.use_modality_gates  = bool(getattr(fc, 'use_modality_gates',   True))
        self.use_camera_residual = bool(getattr(fc, 'use_camera_residual',  True))
        self.use_radar_residual  = bool(getattr(fc, 'use_radar_residual',   True))


        self.cam_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(C, fc.num_heads, dropout=fc.dropout, batch_first=True)
            for _ in range(fc.num_layers)
        ])
        self.cam_attn_norms = nn.ModuleList([nn.LayerNorm(C) for _ in range(fc.num_layers)])
        self.cam_ffns = nn.ModuleList([
            nn.Sequential(nn.Linear(C, C * 4), nn.GELU(), nn.Linear(C * 4, C))
            for _ in range(fc.num_layers)
        ])
        self.cam_ffn_norms = nn.ModuleList([nn.LayerNorm(C) for _ in range(fc.num_layers)])

        self.rad_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(C, fc.num_heads, dropout=fc.dropout, batch_first=True)
            for _ in range(fc.num_layers)
        ])
        self.rad_attn_norms = nn.ModuleList([nn.LayerNorm(C) for _ in range(fc.num_layers)])
        self.rad_ffns = nn.ModuleList([
            nn.Sequential(nn.Linear(C, C * 4), nn.GELU(), nn.Linear(C * 4, C))
            for _ in range(fc.num_layers)
        ])
        self.rad_ffn_norms = nn.ModuleList([nn.LayerNorm(C) for _ in range(fc.num_layers)])


        attn_dropout = float(getattr(fc, 'dropout', 0.1))
        self.inter_dropout = nn.Dropout(attn_dropout) if attn_dropout > 0.0 else nn.Identity()

        fuse_in = C * 4 + (2 if self.use_bev_coordconv else 0)
        self.fuse = nn.Sequential(
            nn.Conv2d(fuse_in, C, 1),
            _norm2d(C),
            nn.ReLU(inplace=True),
            nn.Conv2d(C, C, 3, padding=1),
            _norm2d(C),
            nn.ReLU(inplace=True),
        )

        self.camera_residual = nn.Sequential(
            nn.Conv2d(C, C, 3, padding=1), _norm2d(C), nn.ReLU(inplace=True),
            nn.Conv2d(C, C, 1),
        )
        self.radar_residual = nn.Sequential(
            nn.Conv2d(C, C, 3, padding=1), _norm2d(C), nn.ReLU(inplace=True),
            nn.Conv2d(C, C, 1),
        )
        self.modality_gate = nn.Sequential(
            nn.Conv2d(C * 2, C, 1), _norm2d(C), nn.ReLU(inplace=True),
            nn.Conv2d(C, 2, 1),
        ) if self.use_modality_gates else None
        if self.modality_gate is not None:

            last = self.modality_gate[-1]
            nn.init.zeros_(last.weight)
            nn.init.constant_(last.bias[0], 0.0)
            nn.init.constant_(last.bias[1], float(getattr(fc, 'radar_gate_bias', 0.6)))

        self.camera_alpha = nn.Parameter(torch.tensor(float(getattr(fc, 'camera_residual_init', -1.3))))
        self.radar_alpha  = nn.Parameter(torch.tensor(float(getattr(fc, 'radar_residual_init', -0.3))))


        H_attn = cfg.data.bev_h // self.attn_downsample
        W_attn = cfg.data.bev_w // self.attn_downsample
        self._pos_h = H_attn
        self._pos_w = W_attn
        self.cam_pos_embed = nn.Parameter(torch.zeros(1, H_attn * W_attn, C))
        self.rad_pos_embed = nn.Parameter(torch.zeros(1, H_attn * W_attn, C))
        nn.init.normal_(self.cam_pos_embed, std=0.02)
        nn.init.normal_(self.rad_pos_embed, std=0.02)

        self.out_conv = nn.Sequential(
            nn.Conv2d(C, C, 3, padding=1), _norm2d(C), nn.ReLU(inplace=True),
        )


    # -----------------------------------------------------------------------------
    # Name: CAMF._to_seq
    # Type: Method
    # Description: Converts data to seq for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def _to_seq(self, x):
        return x.flatten(2).permute(0, 2, 1).contiguous()

    # -----------------------------------------------------------------------------
    # Name: CAMF._from_seq
    # Type: Method
    # Description: Builds data from seq for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def _from_seq(self, x, B, C, H, W):
        return x.permute(0, 2, 1).reshape(B, C, H, W).contiguous()

    # -----------------------------------------------------------------------------
    # Name: CAMF._downsample_for_attention
    # Type: Method
    # Description: Handles downsample for attention as an internal helper for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def _downsample_for_attention(self, x):
        if self.attn_downsample <= 1:
            return x
        return F.avg_pool2d(x, kernel_size=self.attn_downsample, stride=self.attn_downsample)

    # -----------------------------------------------------------------------------
    # Name: CAMF._get_pos_embed
    # Type: Method
    # Description: Returns positive embed for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def _get_pos_embed(self, embed: torch.Tensor, h: int, w: int) -> torch.Tensor:


        if embed.shape[1] == h * w:
            return embed
        C = embed.shape[2]
        pos = embed.permute(0, 2, 1).reshape(1, C, self._pos_h, self._pos_w)
        pos = F.interpolate(pos, size=(h, w), mode='bilinear', align_corners=False)
        return pos.reshape(1, C, h * w).permute(0, 2, 1)

    # -----------------------------------------------------------------------------
    # Name: CAMF._coord_channels
    # Type: Method
    # Description: Handles coord channels as an internal helper for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def _coord_channels(self, B, H, W, device, dtype):
        ys = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype).view(1, 1, H, 1).expand(B, 1, H, W)
        xs = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype).view(1, 1, 1, W).expand(B, 1, H, W)
        return torch.cat([ys, xs], dim=1)


    # -----------------------------------------------------------------------------
    # Name: CAMF.forward
    # Type: Method
    # Description: Runs CAMF on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, cam_bev: torch.Tensor, rad_bev: torch.Tensor) -> torch.Tensor:
        B, _, H, W = cam_bev.shape


        if rad_bev.shape[-2:] != (H, W):
            rad_bev = F.interpolate(
                rad_bev, size=(H, W), mode='bilinear', align_corners=False
            )

        cam_feat = self.cam_proj(cam_bev)
        rad_feat = self.rad_proj(rad_bev)
        C = cam_feat.shape[1]


        cam_feat_raw = cam_feat
        rad_feat_raw = rad_feat
        rad_feat = self.radar_aligner(target_bev=cam_feat_raw, source_bev=rad_feat_raw)
        cam_feat = self.camera_aligner(target_bev=rad_feat_raw, source_bev=cam_feat_raw)


        cam_attn_feat = self._downsample_for_attention(cam_feat)
        rad_attn_feat = self._downsample_for_attention(rad_feat)
        _, _, h_cam_attn, w_cam_attn = cam_attn_feat.shape
        _, _, h_rad_attn, w_rad_attn = rad_attn_feat.shape


        cam_pos = self._get_pos_embed(self.cam_pos_embed, h_cam_attn, w_cam_attn)
        rad_pos = self._get_pos_embed(self.rad_pos_embed, h_rad_attn, w_rad_attn)

        cam_x = self._to_seq(cam_attn_feat) + cam_pos
        rad_x = self._to_seq(rad_attn_feat) + rad_pos


        for i in range(cfg.fusion.num_layers):

            a, _ = self.cam_attn_layers[i](cam_x, rad_x, rad_x)
            cam_x = self.cam_attn_norms[i](cam_x + self.inter_dropout(a))
            cam_x = self.cam_ffn_norms[i](cam_x + self.cam_ffns[i](cam_x))


            a, _ = self.rad_attn_layers[i](rad_x, cam_x, cam_x)
            rad_x = self.rad_attn_norms[i](rad_x + self.inter_dropout(a))
            rad_x = self.rad_ffn_norms[i](rad_x + self.rad_ffns[i](rad_x))

        cam_cross = self._from_seq(cam_x, B, C, h_cam_attn, w_cam_attn)
        rad_cross = self._from_seq(rad_x, B, C, h_rad_attn, w_rad_attn)


        if cam_cross.shape[-2:] != (H, W) or rad_cross.shape[-2:] != (H, W):
            cam_cross = F.interpolate(cam_cross, size=(H, W), mode='bilinear', align_corners=False)
            rad_cross = F.interpolate(rad_cross, size=(H, W), mode='bilinear', align_corners=False)


        fuse_inputs = [cam_feat, rad_feat, cam_cross, rad_cross]
        if self.use_bev_coordconv:
            fuse_inputs.append(self._coord_channels(B, H, W, cam_feat.device, cam_feat.dtype))
        fused = self.fuse(torch.cat(fuse_inputs, dim=1))


        if self.modality_gate is not None:
            gates = torch.softmax(self.modality_gate(torch.cat([cam_feat, rad_feat], dim=1)), dim=1)
            fused = fused + gates[:, 0:1] * cam_feat + gates[:, 1:2] * rad_feat


        if self.use_camera_residual:
            fused = fused + torch.sigmoid(self.camera_alpha) * self.camera_residual(cam_feat)
        if self.use_radar_residual:
            fused = fused + torch.sigmoid(self.radar_alpha)  * self.radar_residual(rad_feat)

        return self.out_conv(fused)


# -----------------------------------------------------------------------------
# Name: BEVNeck
# Type: Class
# Description: Refines fused BEV features before the detection and auxiliary heads.
# -----------------------------------------------------------------------------
class BEVNeck(nn.Module):


    # -----------------------------------------------------------------------------
    # Name: BEVNeck.__init__
    # Type: Method
    # Description: Initializes BEVNeck with the layers, buffers, or state needed by camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        mid = out_channels


        self.s1 = nn.Sequential(
            nn.Conv2d(in_channels, mid, 3, padding=1, bias=False),
            _norm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1, bias=False),
            _norm2d(mid),
            nn.ReLU(inplace=True),
        )


        self.s2 = nn.Sequential(
            nn.Conv2d(in_channels, mid, 3, stride=2, padding=1, bias=False),
            _norm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1, bias=False),
            _norm2d(mid),
            nn.ReLU(inplace=True),
        )


        self.s3 = nn.Sequential(
            nn.Conv2d(in_channels, mid, 3, stride=2, padding=1, bias=False),
            _norm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, stride=2, padding=1, bias=False),
            _norm2d(mid),
            nn.ReLU(inplace=True),
        )


        self.fuse = nn.Sequential(
            nn.Conv2d(mid * 3, out_channels, 1, bias=False),
            _norm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            _norm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    # -----------------------------------------------------------------------------
    # Name: BEVNeck.forward
    # Type: Method
    # Description: Runs BEVNeck on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[-2:]

        feat_s1 = self.s1(x)
        feat_s2 = F.interpolate(self.s2(x), size=(H, W),
                                mode='bilinear', align_corners=False)
        feat_s3 = F.interpolate(self.s3(x), size=(H, W),
                                mode='bilinear', align_corners=False)

        return self.fuse(torch.cat([feat_s1, feat_s2, feat_s3], dim=1))


# -----------------------------------------------------------------------------
# Name: DecoupledBoxRegressionHead
# Type: Class
# Description: Predicts box regression channels through separate branches for more stable 3D box learning.
# -----------------------------------------------------------------------------
class DecoupledBoxRegressionHead(nn.Module):


    # -----------------------------------------------------------------------------
    # Name: DecoupledBoxRegressionHead.__init__
    # Type: Method
    # Description: Initializes DecoupledBoxRegressionHead with the layers, buffers, or state needed by camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def __init__(self, in_channels: int, mid_channels: int = None, reg_dim: int = 10):
        super().__init__()
        self.reg_dim = int(reg_dim)
        mid = int(mid_channels if mid_channels is not None else max(64, in_channels // 2))

        # -----------------------------------------------------------------------------
        # Name: DecoupledBoxRegressionHead.__init__.branch
        # Type: Method
        # Description: Builds the required data for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
        # -----------------------------------------------------------------------------
        def branch(out_ch: int):
            return nn.Sequential(
                nn.Conv2d(in_channels, mid, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid, mid, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid, out_ch, 1),
            )

        if self.reg_dim != 10:
            self.fallback = branch(self.reg_dim)
            self.center = self.size = self.yaw = self.velocity = None
            self._init_final(self.fallback[-1], bias_value=0.0)
        else:
            self.fallback = None
            self.center = branch(3)
            self.size = branch(3)
            self.yaw = branch(2)
            self.velocity = branch(2)

            self._init_final(self.center[-1], bias_value=0.0)
            self._init_final(self.size[-1], bias_value=0.0)
            self._init_final(self.velocity[-1], bias_value=0.0)
            self._init_final(self.yaw[-1], bias_value=0.0)
            with torch.no_grad():
                self.yaw[-1].bias[0] = 0.0
                self.yaw[-1].bias[1] = 1.0

    # -----------------------------------------------------------------------------
    # Name: DecoupledBoxRegressionHead._init_final
    # Type: Method
    # Description: Initializes final for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    @staticmethod
    def _init_final(layer: nn.Conv2d, bias_value: float = 0.0):
        nn.init.zeros_(layer.weight)
        nn.init.constant_(layer.bias, float(bias_value))

    # -----------------------------------------------------------------------------
    # Name: DecoupledBoxRegressionHead.forward
    # Type: Method
    # Description: Runs DecoupledBoxRegressionHead on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fallback is not None:
            return self.fallback(x)
        return torch.cat([
            self.center(x),
            self.size(x),
            self.yaw(x),
            self.velocity(x),
        ], dim=1)

# -----------------------------------------------------------------------------
# Name: CenterPointHead
# Type: Class
# Description: Predicts CenterPoint-style heatmap and regression outputs for BEV 3D detection.
# -----------------------------------------------------------------------------
class CenterPointHead(nn.Module):


    # -----------------------------------------------------------------------------
    # Name: CenterPointHead.__init__
    # Type: Method
    # Description: Initializes CenterPointHead with the layers, buffers, or state needed by camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def __init__(self, in_channels=None, use_quality: bool = False):
        super().__init__()
        hc = cfg.head
        C = int(in_channels if in_channels is not None else hc.in_channels)
        mid = hc.heatmap_channels
        nc = hc.num_classes
        self.use_quality = bool(use_quality)


        self.use_candidate_verifier = bool(getattr(cfg.train, 'use_candidate_verifier_head', False))

        self.shared = nn.Sequential(
            nn.Conv2d(C, mid, 3, padding=1),
            _norm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1),
            _norm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.heatmap = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, nc, 1),
        )
        if bool(getattr(cfg.head, 'use_decoupled_box_head', True)):
            self.regression = DecoupledBoxRegressionHead(mid, mid_channels=mid, reg_dim=hc.reg_dim)
        else:
            self.regression = nn.Sequential(
                nn.Conv2d(mid, mid, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(mid, hc.reg_dim, 1),
            )
        self.quality = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, 1, 1),
        ) if self.use_quality else None

        self.candidate_verifier = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, nc, 1),
        ) if self.use_candidate_verifier else None

        nn.init.constant_(self.heatmap[-1].bias, -3.5)
        if self.quality is not None:
            nn.init.constant_(self.quality[-1].bias, -3.5)
        if self.candidate_verifier is not None:


            nn.init.constant_(self.candidate_verifier[-1].bias, 2.0)

    # -----------------------------------------------------------------------------
    # Name: CenterPointHead.forward
    # Type: Method
    # Description: Runs CenterPointHead on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, x):
        x = self.shared(x)
        heat = self.heatmap(x)
        reg = self.regression(x)
        quality = self.quality(x) if self.quality is not None else None
        verifier = self.candidate_verifier(x) if self.candidate_verifier is not None else None
        if quality is not None or verifier is not None:
            return heat, reg, quality, verifier
        return heat, reg


# -----------------------------------------------------------------------------
# Name: CameraDepthAwareBEVHead
# Type: Class
# Description: Predicts camera-only BEV scores while using depth confidence to suppress unreliable regions.
# -----------------------------------------------------------------------------
class CameraDepthAwareBEVHead(nn.Module):


    # -----------------------------------------------------------------------------
    # Name: CameraDepthAwareBEVHead.__init__
    # Type: Method
    # Description: Initializes CameraDepthAwareBEVHead with the layers, buffers, or state needed by camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def __init__(self, cam_bev_channels: int):
        super().__init__()
        hc = cfg.head
        mid = hc.heatmap_channels
        C = cam_bev_channels


        hidden = int(getattr(cfg.camera, 'camera_bev_head_hidden', max(mid, C)))
        hidden = max(mid, hidden)
        _grp_c = 16 if C % 16 == 0 else 8 if C % 8 == 0 else 1
        _grp_h = 32 if hidden % 32 == 0 else 16 if hidden % 16 == 0 else 8 if hidden % 8 == 0 else 1

        self.adapter = nn.Sequential(
            nn.Conv2d(C, hidden, 3, padding=1, bias=False),
            nn.GroupNorm(_grp_h, hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.GroupNorm(_grp_h, hidden),
            nn.SiLU(inplace=True),
        )


        self.depth_gate = nn.Sequential(
            nn.Conv2d(hidden + 1, hidden, 1, bias=False),
            nn.Sigmoid(),
        )


        self.use_depth_gate = bool(getattr(cfg.train, 'use_camera_bev_depth_gate', False))
        self.depth_gate_soft_min = float(getattr(cfg.train, 'camera_bev_depth_gate_soft_min', 0.50))


        self.use_object_prior = bool(getattr(cfg.camera, 'camera_bev_object_prior_enabled', True))
        self.object_prior = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.GroupNorm(_grp_h, hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 1),
        ) if self.use_object_prior else None
        self.object_prior_alpha = nn.Parameter(torch.tensor(float(getattr(cfg.camera, 'camera_bev_object_prior_init', -1.0))))
        if self.object_prior is not None:
            nn.init.constant_(self.object_prior[-1].bias, -2.0)


        self.context = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.GroupNorm(_grp_h, hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(_grp_h, hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=4, dilation=4, bias=False),
            nn.GroupNorm(_grp_h, hidden),
            nn.SiLU(inplace=True),
        )
        self.context_alpha = nn.Parameter(torch.tensor(-0.7))


        self.shared = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.GroupNorm(_grp_h, hidden),
            nn.SiLU(inplace=True),
        )
        self.heatmap = nn.Sequential(
            nn.Conv2d(hidden, mid, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, hc.num_classes, 1),
        )
        if bool(getattr(cfg.head, 'use_decoupled_box_head', True)):
            self.regression = DecoupledBoxRegressionHead(hidden, mid_channels=mid, reg_dim=hc.reg_dim)
        else:
            self.regression = nn.Sequential(
                nn.Conv2d(hidden, mid, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid, hc.reg_dim, 1),
            )
        nn.init.constant_(self.heatmap[-1].bias, -3.5)

    # -----------------------------------------------------------------------------
    # Name: CameraDepthAwareBEVHead._depth_confidence_bev
    # Type: Method
    # Description: Handles depth confidence BEV as an internal helper for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def _depth_confidence_bev(
        self,
        depth_logits: torch.Tensor,
        bev_h: int,
        bev_w: int,
    ) -> torch.Tensor:


        B, N, D, Hf, Wf = depth_logits.shape


        depth_prob = depth_logits.float().softmax(dim=2)


        entropy = -(depth_prob * (depth_prob + 1e-8).log()).sum(dim=2)


        max_entropy = float(torch.tensor(float(D)).log().item())
        confidence = 1.0 - (entropy / max_entropy).clamp(0.0, 1.0)


        conf_flat = confidence.reshape(B * N, 1, Hf, Wf)
        conf_bev = F.interpolate(
            conf_flat.to(dtype=torch.float32),
            size=(bev_h, bev_w),
            mode='bilinear',
            align_corners=False,
        ).reshape(B, N, bev_h, bev_w)

        conf_bev = conf_bev.max(dim=1, keepdim=True).values
        return conf_bev

    # -----------------------------------------------------------------------------
    # Name: CameraDepthAwareBEVHead.forward
    # Type: Method
    # Description: Runs CameraDepthAwareBEVHead on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(
        self,
        cam_bev: torch.Tensor,
        depth_logits: torch.Tensor = None,
    ):


        x = self.adapter(cam_bev)

        if depth_logits is not None and bool(getattr(cfg.train, 'use_camera_bev_depth_gate', False)):
            bev_h, bev_w = cam_bev.shape[-2:]
            conf = self._depth_confidence_bev(depth_logits, bev_h, bev_w)


            gate = self.depth_gate(
                torch.cat([x, conf.to(dtype=x.dtype)], dim=1)
            )
            min_gate = float(getattr(cfg.train, 'camera_bev_depth_gate_min', 0.50))
            min_gate = max(0.0, min(min_gate, 1.0))
            x = x * (min_gate + (1.0 - min_gate) * gate)

        if self.object_prior is not None:
            obj = torch.sigmoid(self.object_prior(x).float()).to(dtype=x.dtype)
            floor = float(getattr(cfg.camera, 'camera_bev_object_prior_floor', 0.65))
            floor = max(0.0, min(floor, 1.0))
            obj_gate = floor + (1.0 - floor) * obj
            a_obj = torch.sigmoid(self.object_prior_alpha).to(dtype=x.dtype)

            x = x * (1.0 + a_obj * (obj_gate - 1.0))


        x = x + torch.sigmoid(self.context_alpha).to(dtype=x.dtype) * self.context(x)
        x = self.shared(x)
        return self.heatmap(x), self.regression(x)


# -----------------------------------------------------------------------------
# Name: SmallObjectCameraHead
# Type: Class
# Description: Adds a camera-guided auxiliary head for small or radar-weak classes such as pedestrians and cones.
# -----------------------------------------------------------------------------
class SmallObjectCameraHead(nn.Module):


    # -----------------------------------------------------------------------------
    # Name: SmallObjectCameraHead.__init__
    # Type: Method
    # Description: Initializes SmallObjectCameraHead with the layers, buffers, or state needed by camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def __init__(self, in_channels: int):
        super().__init__()
        mid = max(64, int(cfg.head.heatmap_channels))
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, mid, 3, padding=1),
            _norm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1),
            _norm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, cfg.head.num_classes, 1),
        )
        nn.init.constant_(self.net[-1].bias, -3.5)

    # -----------------------------------------------------------------------------
    # Name: SmallObjectCameraHead.forward
    # Type: Method
    # Description: Runs SmallObjectCameraHead on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, cam_bev):
        return self.net(cam_bev)


# -----------------------------------------------------------------------------
# Name: CameraGuidedBEVFusion
# Type: Class
# Description: Uses camera BEV objectness as a prior to recalibrate fused BEV features before final detection.
# -----------------------------------------------------------------------------
class CameraGuidedBEVFusion(nn.Module):


    # -----------------------------------------------------------------------------
    # Name: CameraGuidedBEVFusion.__init__
    # Type: Method
    # Description: Initializes CameraGuidedBEVFusion with the layers, buffers, or state needed by camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def __init__(self, fused_channels: int, cam_channels: int, num_classes: int):
        super().__init__()
        C = int(fused_channels)
        cam_C = int(cam_channels)
        nc = int(num_classes)
        hidden = max(32, C // 2)

        # -----------------------------------------------------------------------------
        # Name: CameraGuidedBEVFusion.__init__._gn
        # Type: Method
        # Description: Handles GroupNorm as an internal helper for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
        # -----------------------------------------------------------------------------
        def _gn(ch: int):
            groups = 32 if ch % 32 == 0 else 16 if ch % 16 == 0 else 8 if ch % 8 == 0 else 1
            return nn.GroupNorm(groups, ch)

        self.cam_proj = nn.Sequential(
            nn.Conv2d(cam_C, C, 3, padding=1, bias=False),
            _gn(C),
            nn.SiLU(inplace=True),
            nn.Conv2d(C, C, 3, padding=1, bias=False),
            _gn(C),
            nn.SiLU(inplace=True),
        )
        self.heat_proj = nn.Sequential(
            nn.Conv2d(nc + 1, hidden, 3, padding=1, bias=False),
            _gn(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, C, 3, padding=1, bias=False),
            _gn(C),
            nn.SiLU(inplace=True),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(C * 3 + 1, C, 1, bias=False),
            _gn(C),
            nn.SiLU(inplace=True),
            nn.Conv2d(C, C, 1),
            nn.Sigmoid(),
        )
        self.update = nn.Sequential(
            nn.Conv2d(C * 3, C, 3, padding=1, bias=False),
            _gn(C),
            nn.SiLU(inplace=True),
            nn.Conv2d(C, C, 3, padding=1, bias=False),
            _gn(C),
            nn.SiLU(inplace=True),
        )

        init = float(getattr(cfg.fusion, 'camera_guided_fusion_init', -2.2))
        self.alpha = nn.Parameter(torch.tensor(init))

        class_weights = getattr(cfg.fusion, 'camera_guided_class_weights', None)
        if class_weights is None or len(class_weights) != nc:
            class_weights = [1.0] * nc
        cw = torch.tensor([float(x) for x in class_weights], dtype=torch.float32).view(1, nc, 1, 1)
        self.register_buffer('class_weights', cw, persistent=False)
        self.obj_power = float(getattr(cfg.fusion, 'camera_guided_obj_power', 0.75))
        self.prior_floor = float(getattr(cfg.fusion, 'camera_guided_prior_floor', 0.0))

    # -----------------------------------------------------------------------------
    # Name: CameraGuidedBEVFusion.forward
    # Type: Method
    # Description: Runs CameraGuidedBEVFusion on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, fused_feat: torch.Tensor, cam_bev: torch.Tensor, cam_heat_logits: torch.Tensor) -> torch.Tensor:
        if cam_bev is None or cam_heat_logits is None:
            return fused_feat

        H, W = fused_feat.shape[-2:]
        if cam_bev.shape[-2:] != (H, W):
            cam_bev = F.interpolate(cam_bev, size=(H, W), mode='bilinear', align_corners=False)
        if cam_heat_logits.shape[-2:] != (H, W):
            cam_heat_logits = F.interpolate(cam_heat_logits, size=(H, W), mode='bilinear', align_corners=False)

        if bool(getattr(cfg.fusion, 'camera_guided_fusion_detach_cam_bev', False)):
            cam_bev = cam_bev.detach()
        if bool(getattr(cfg.fusion, 'camera_guided_fusion_detach_heat', True)):
            cam_heat_logits = cam_heat_logits.detach()

        cam_prob = torch.sigmoid(cam_heat_logits.float()).clamp(0.0, 1.0).to(dtype=fused_feat.dtype)
        cw = self.class_weights.to(device=cam_prob.device, dtype=cam_prob.dtype)
        cam_prob_weighted = (cam_prob * cw).clamp(0.0, 1.0)
        cam_obj = cam_prob_weighted.amax(dim=1, keepdim=True)
        if abs(float(self.obj_power) - 1.0) > 1e-6:
            cam_obj = cam_obj.clamp(0.0, 1.0).pow(max(0.10, float(self.obj_power)))
        if float(self.prior_floor) > 0.0:

            base_obj = cam_prob.amax(dim=1, keepdim=True)
            cam_obj = torch.maximum(cam_obj, base_obj * min(float(self.prior_floor), 1.0))

        cam_feat = self.cam_proj(cam_bev.to(dtype=fused_feat.dtype))
        heat_feat = self.heat_proj(torch.cat([cam_prob, cam_obj], dim=1))
        gate = self.gate(torch.cat([fused_feat, cam_feat, heat_feat, cam_obj], dim=1))
        update = self.update(torch.cat([fused_feat, cam_feat, heat_feat], dim=1))

        a = torch.sigmoid(self.alpha).to(dtype=fused_feat.dtype)
        return fused_feat + a * gate * update


# -----------------------------------------------------------------------------
# Name: CARMADet
# Type: Class
# Description: Defines the complete camera-radar BEV detector used for training, validation, and real-time inference.
# -----------------------------------------------------------------------------
class CARMADet(nn.Module):

    # -----------------------------------------------------------------------------
    # Name: CARMADet.__init__
    # Type: Method
    # Description: Initializes CARMADet with the layers, buffers, or state needed by camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def __init__(self):
        super().__init__()
        self.camera_encoder = CameraEncoder()
        self.radar_encoder  = RadarBEVNet()
        self.camf           = CAMF()


        self.bev_neck = BEVNeck(
            in_channels=cfg.fusion.out_channels,
            out_channels=cfg.neck.out_channels,
        )


        self.bev_transformer = LightBEVTransformerBlock(
            channels=cfg.neck.out_channels,
            enabled=bool(getattr(cfg.fusion, 'use_bev_transformer', False)),
            num_layers=int(getattr(cfg.fusion, 'bev_transformer_layers', 1)),
            window_size=int(getattr(cfg.fusion, 'bev_transformer_window', 8)),
            num_heads=int(getattr(cfg.fusion, 'bev_transformer_heads', 4)),
            mlp_ratio=float(getattr(cfg.fusion, 'bev_transformer_mlp_ratio', 2.0)),
            dropout=float(getattr(cfg.fusion, 'bev_transformer_dropout', 0.05)),
            init_alpha=float(getattr(cfg.fusion, 'bev_transformer_init', -4.0)),
        )


        self.head = CenterPointHead(
            in_channels=cfg.neck.out_channels,
            use_quality=bool(getattr(cfg.train, 'use_quality_head', True))
        )


        self.lidar_aux_head = (
            LidarAuxHead(cfg.neck.out_channels) if has_lidar_aux_enabled() else None
        )


        self.camera_lidar_focus_head = (
            CameraLidarFocusHead(cfg.camera.bev_channels)
            if has_camera_lidar_focus_enabled() else None
        )


        self.camera_2d_aux_head = getattr(self.camera_encoder, 'semantic_head', None)


        self.camera_bev_head = (
            CameraDepthAwareBEVHead(cam_bev_channels=cfg.camera.bev_channels)
            if (bool(getattr(cfg.train, 'use_camera_bev_det_aux', True))
                or bool(getattr(cfg.train, 'use_camera_bev_score_fusion', True)))
            else None
        )


        self.camera_bev_transformer = LightBEVTransformerBlock(
            channels=cfg.camera.bev_channels,
            enabled=bool(getattr(cfg.camera, 'use_camera_bev_transformer', False)),
            num_layers=int(getattr(cfg.camera, 'camera_bev_transformer_layers', 1)),
            window_size=int(getattr(cfg.camera, 'camera_bev_transformer_window', 8)),
            num_heads=int(getattr(cfg.camera, 'camera_bev_transformer_heads', 4)),
            mlp_ratio=float(getattr(cfg.camera, 'camera_bev_transformer_mlp_ratio', 2.0)),
            dropout=float(getattr(cfg.camera, 'camera_bev_transformer_dropout', 0.05)),
            init_alpha=float(getattr(cfg.camera, 'camera_bev_transformer_init', -4.0)),
        )


        self.camera_guided_fusion = (
            CameraGuidedBEVFusion(
                fused_channels=cfg.neck.out_channels,
                cam_channels=cfg.camera.bev_channels,
                num_classes=cfg.head.num_classes,
            )
            if (self.camera_bev_head is not None
                and bool(getattr(cfg.fusion, 'use_camera_guided_fusion', True)))
            else None
        )

        self.small_object_head = (
            SmallObjectCameraHead(cfg.camera.bev_channels)
            if bool(getattr(cfg.train, 'use_small_object_camera_rescue', True))
            else None
        )

    # -----------------------------------------------------------------------------
    # Name: CARMADet._small_class_mask
    # Type: Method
    # Description: Builds or applies a mask used by camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def _small_class_mask(self, device, dtype):
        names = list(getattr(cfg.train, 'small_object_rescue_classes', []))
        name_to_idx = {name: i for i, name in enumerate(cfg.head.class_names)}
        mask = torch.zeros(1, cfg.head.num_classes, 1, 1, device=device, dtype=dtype)
        for name in names:
            if name in name_to_idx:
                mask[:, name_to_idx[name], :, :] = 1.0
        return mask

    # -----------------------------------------------------------------------------
    # Name: CARMADet._camera_score_class_weights
    # Type: Method
    # Description: Builds or returns training weights used by camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def _camera_score_class_weights(self, device, dtype):
        weights = getattr(cfg.train, 'camera_bev_score_fusion_class_weights', None)
        if (not bool(getattr(cfg.train, 'use_camera_bev_score_class_weights', True))
                or weights is None or len(weights) != int(cfg.head.num_classes)):
            return torch.ones(1, cfg.head.num_classes, 1, 1, device=device, dtype=dtype)
        return torch.tensor([float(x) for x in weights], device=device, dtype=dtype).view(1, cfg.head.num_classes, 1, 1)

    # -----------------------------------------------------------------------------
    # Name: CARMADet._apply_quality_score
    # Type: Method
    # Description: Applies quality score for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def _apply_quality_score(self, heat_logits, quality_logits):
        if quality_logits is None or not bool(getattr(cfg.train, 'use_quality_score_at_inference', True)):
            return heat_logits
        heat_prob = torch.sigmoid(heat_logits).clamp(1e-6, 1.0 - 1e-6)
        quality_prob = torch.sigmoid(quality_logits).clamp(1e-6, 1.0 - 1e-6)
        power = float(getattr(cfg.train, 'quality_score_power', 0.35))


        floor = float(getattr(cfg.train, 'quality_score_floor', 0.75))
        floor = max(0.0, min(floor, 1.0))
        factor = floor + (1.0 - floor) * quality_prob.pow(max(0.0, power))
        fused_prob = (heat_prob * factor).clamp(1e-6, 1.0 - 1e-6)
        return torch.log(fused_prob / (1.0 - fused_prob))


    # -----------------------------------------------------------------------------
    # Name: CARMADet._candidate_verifier_class_mask
    # Type: Method
    # Description: Builds or applies a mask used by camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def _candidate_verifier_class_mask(self, device, dtype):

        names = list(getattr(cfg.train, 'candidate_verifier_classes', []))
        name_to_idx = {name: i for i, name in enumerate(cfg.head.class_names)}
        mask = torch.zeros(1, cfg.head.num_classes, 1, 1, device=device, dtype=dtype)
        for name in names:
            if name in name_to_idx:
                mask[:, name_to_idx[name], :, :] = 1.0
        return mask

    # -----------------------------------------------------------------------------
    # Name: CARMADet._apply_candidate_verifier_score
    # Type: Method
    # Description: Applies candidate verifier score for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def _apply_candidate_verifier_score(self, heat_logits, verifier_logits):


        if verifier_logits is None:
            return heat_logits
        if not bool(getattr(cfg.train, 'use_candidate_verifier_at_inference', True)):
            return heat_logits

        heat_prob = torch.sigmoid(heat_logits).clamp(1e-6, 1.0 - 1e-6)
        verifier_prob = torch.sigmoid(verifier_logits).clamp(1e-6, 1.0 - 1e-6)
        if verifier_prob.shape[1] == 1 and heat_prob.shape[1] > 1:
            verifier_prob = verifier_prob.expand_as(heat_prob)
        if verifier_prob.shape[1] != heat_prob.shape[1]:
            return heat_logits

        power = float(getattr(cfg.train, 'candidate_verifier_score_power', 0.75))
        mask = self._candidate_verifier_class_mask(heat_prob.device, heat_prob.dtype)

        mode = str(getattr(cfg.train, 'candidate_verifier_mode', 'soft')).strip().lower()
        if mode in {'old', 'hard', 'mul'}:
            verifier_factor = verifier_prob.pow(power)
        else:


            floor = float(getattr(cfg.train, 'candidate_verifier_floor', 0.80))
            floor = max(0.0, min(floor, 1.0))
            verifier_factor = floor + (1.0 - floor) * verifier_prob.pow(power)

        refined_prob = (heat_prob * verifier_factor).clamp(1e-6, 1.0 - 1e-6)

        min_heat = float(getattr(cfg.train, 'candidate_verifier_min_heat_score', 0.25))
        if min_heat > 0.0:
            apply_mask = mask * (heat_prob >= min_heat).to(dtype=heat_prob.dtype)
        else:
            apply_mask = mask

        fused_prob = (heat_prob * (1.0 - apply_mask) + refined_prob * apply_mask).clamp(1e-6, 1.0 - 1e-6)
        return torch.log(fused_prob / (1.0 - fused_prob))

    # -----------------------------------------------------------------------------
    # Name: CARMADet._cfg_env_float
    # Type: Method
    # Description: Handles configuration environment float as an internal helper for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def _cfg_env_float(self, section_name: str, attr_name: str, env_name: str, default: float) -> float:

        try:
            section = getattr(cfg, section_name, None)
            if section is not None and hasattr(section, attr_name):
                return float(getattr(section, attr_name))
        except Exception:
            pass
        try:
            return float(os.environ.get(env_name, str(default)))
        except Exception:
            return float(default)

    # -----------------------------------------------------------------------------
    # Name: CARMADet._cfg_env_bool
    # Type: Method
    # Description: Handles configuration environment bool as an internal helper for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def _cfg_env_bool(self, section_name: str, attr_name: str, env_name: str, default: bool) -> bool:
        try:
            section = getattr(cfg, section_name, None)
            if section is not None and hasattr(section, attr_name):
                return bool(getattr(section, attr_name))
        except Exception:
            pass
        val = str(os.environ.get(env_name, "1" if default else "0")).strip().lower()
        return val not in {"0", "false", "no", "off", ""}

    # -----------------------------------------------------------------------------
    # Name: CARMADet._stage_allows_modality_dropout
    # Type: Method
    # Description: Handles stage allows modality dropout as an internal helper for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def _stage_allows_modality_dropout(self) -> bool:

        if not self._cfg_env_bool("fusion", "use_modality_dropout", "USE_MODALITY_DROPOUT", True):
            return False
        stage = str(getattr(cfg.train, "train_stage", os.environ.get("TRAIN_STAGE", "all"))).strip().lower()
        stage = {
            "camera_2d": "camera2d",
            "cam2d": "camera2d",
            "cam_bev": "camera_bev",
            "fusion_head": "fusion",
            "all_heads": "heads",
        }.get(stage, stage)
        allowed_raw = os.environ.get("MODALITY_DROPOUT_STAGES", "fusion,all")
        allowed = {s.strip().lower() for s in allowed_raw.split(",") if s.strip()}
        return stage in allowed

    # -----------------------------------------------------------------------------
    # Name: CARMADet._apply_modality_dropout
    # Type: Method
    # Description: Applies modality dropout for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def _apply_modality_dropout(self, cam_bev: torch.Tensor, rad_bev: torch.Tensor):

        if (not self.training) or (not self._stage_allows_modality_dropout()):
            return cam_bev, rad_bev, None

        radar_drop_p = self._cfg_env_float("fusion", "radar_dropout_prob", "RADAR_DROPOUT_PROB", 0.0)
        camera_drop_p = self._cfg_env_float("fusion", "camera_dropout_prob", "CAMERA_DROPOUT_PROB", 0.0)
        radar_drop_p = max(0.0, float(radar_drop_p))
        camera_drop_p = max(0.0, float(camera_drop_p))
        total_p = radar_drop_p + camera_drop_p
        if total_p <= 0.0:
            return cam_bev, rad_bev, None


        max_total = self._cfg_env_float("fusion", "modality_dropout_max_total", "MODALITY_DROPOUT_MAX_TOTAL", 0.50)
        max_total = max(0.0, min(float(max_total), 0.95))
        if total_p > max_total and max_total > 0.0:
            scale = max_total / total_p
            radar_drop_p *= scale
            camera_drop_p *= scale
            total_p = max_total

        B = int(cam_bev.shape[0])
        r = torch.rand((B, 1, 1, 1), device=cam_bev.device, dtype=torch.float32)
        drop_radar = r < radar_drop_p
        drop_camera = (r >= radar_drop_p) & (r < radar_drop_p + camera_drop_p)

        cam_keep = (~drop_camera).to(dtype=cam_bev.dtype)
        rad_keep = (~drop_radar).to(dtype=rad_bev.dtype)

        cam_for_fusion = cam_bev * cam_keep
        rad_for_fusion = rad_bev * rad_keep
        return cam_for_fusion, rad_for_fusion, cam_keep


    # -----------------------------------------------------------------------------
    # Name: CARMADet._is_camera2d_stage
    # Type: Method
    # Description: Checks whether camera2d stage is active or available before camera-radar BEV detector that aligns, fuses, and predicts 3D detections uses it.
    # -----------------------------------------------------------------------------
    def _is_camera2d_stage(self) -> bool:
        stage = str(getattr(cfg.train, "train_stage", "all")).strip().lower()
        stage = {
            "camera_2d": "camera2d",
            "cam2d": "camera2d",
            "camera2d_aux": "camera2d",
        }.get(stage, stage)
        return stage == "camera2d"

    # -----------------------------------------------------------------------------
    # Name: CARMADet._is_depth_stage
    # Type: Method
    # Description: Checks whether depth stage is active or available before camera-radar BEV detector that aligns, fuses, and predicts 3D detections uses it.
    # -----------------------------------------------------------------------------
    def _is_depth_stage(self) -> bool:
        stage = str(getattr(cfg.train, "train_stage", "all")).strip().lower()
        stage = {
            "depth_aux": "depth",
            "depthnet": "depth",
            "depth_net": "depth",
        }.get(stage, stage)
        return stage == "depth"

    # -----------------------------------------------------------------------------
    # Name: CARMADet._is_camera_bev_stage
    # Type: Method
    # Description: Checks whether camera BEV stage is active or available before camera-radar BEV detector that aligns, fuses, and predicts 3D detections uses it.
    # -----------------------------------------------------------------------------
    def _is_camera_bev_stage(self) -> bool:
        stage = str(getattr(cfg.train, "train_stage", "all")).strip().lower()
        stage = {
            "camera": "camera_bev",
            "cam_bev": "camera_bev",
            "camera_bev_aux": "camera_bev",
            "camera_bev_strong": "camera_bev",
        }.get(stage, stage)
        return stage == "camera_bev"

    # -----------------------------------------------------------------------------
    # Name: CARMADet._dummy_detection_outputs
    # Type: Method
    # Description: Handles dummy detection outputs as an internal helper for camera-radar BEV detector that aligns, fuses, and predicts 3D detections.
    # -----------------------------------------------------------------------------
    def _dummy_detection_outputs(self, imgs: torch.Tensor):
        B = int(imgs.shape[0])


        pred_heat = imgs.new_full((B, cfg.head.num_classes, cfg.data.bev_h, cfg.data.bev_w), -20.0)
        pred_reg = imgs.new_zeros((B, cfg.head.reg_dim, cfg.data.bev_h, cfg.data.bev_w))
        return pred_heat, pred_reg

    # -----------------------------------------------------------------------------
    # Name: CARMADet.forward
    # Type: Method
    # Description: Runs CARMADet on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, imgs, cam2ego, intrinsics, radar, return_aux: bool = False):


        if return_aux and self._is_camera2d_stage() and self.camera_2d_aux_head is not None:
            need_box2d = bool(getattr(cfg.train, 'use_camera_2d_box_aux', False))
            need_mask2d = bool(getattr(cfg.train, 'use_camera_2d_mask_aux', False))
            cam2d_out = self.camera_encoder.forward_camera_2d_logits(imgs, return_box=need_box2d, return_mask=need_mask2d)
            if not isinstance(cam2d_out, tuple):
                cam2d_out = (cam2d_out,)
            camera_2d_logits = cam2d_out[0]
            next_idx = 1
            camera_2d_box = None
            camera_2d_mask = None
            if need_box2d and len(cam2d_out) > next_idx:
                camera_2d_box = cam2d_out[next_idx]; next_idx += 1
            if need_mask2d and len(cam2d_out) > next_idx:
                camera_2d_mask = cam2d_out[next_idx]
            pred_heat, pred_reg = self._dummy_detection_outputs(imgs)
            aux = {'camera_2d': camera_2d_logits}
            if camera_2d_box is not None:
                aux['camera_2d_box'] = camera_2d_box
            if camera_2d_mask is not None:
                aux['camera_2d_mask'] = camera_2d_mask
            return pred_heat, pred_reg, aux


        if return_aux and self._is_depth_stage() and has_depth_aux_enabled():
            depth_logits = self.camera_encoder.forward_depth_logits(
                imgs, cam2ego, intrinsics, radar=radar
            )
            pred_heat, pred_reg = self._dummy_detection_outputs(imgs)
            return pred_heat, pred_reg, {'depth_logits': depth_logits}


        if (
            return_aux
            and self._is_camera_bev_stage()
            and bool(os.environ.get("CAMERA_BEV_FASTPATH", "1").strip().lower() not in {"0", "false", "no", "off", ""})
            and self.camera_bev_head is not None
        ):
            need_camera_2d_logits = bool(
                self.camera_2d_aux_head is not None
                and bool(getattr(cfg.train, 'use_camera_2d_aux', False))
            )
            need_camera_2d_mask = bool(
                need_camera_2d_logits
                and bool(getattr(cfg.train, 'use_camera_2d_mask_aux', False))
            )
            need_camera_2d_box = bool(
                need_camera_2d_logits
                and bool(getattr(cfg.train, 'use_camera_2d_box_aux', False))
            )
            cam_out = self.camera_encoder(
                imgs, cam2ego, intrinsics, radar=radar,
                return_camera_2d_logits=need_camera_2d_logits,
                return_camera_2d_box=need_camera_2d_box,
                return_camera_2d_mask=need_camera_2d_mask,
                return_depth_logits=True,
            )

            cam_bev = cam_out[0] if isinstance(cam_out, tuple) else cam_out
            camera_2d_logits = None
            camera_2d_box = None
            camera_2d_mask = None
            depth_logits = None
            if isinstance(cam_out, tuple):
                next_idx = 1
                if need_camera_2d_logits:
                    camera_2d_logits = cam_out[next_idx]; next_idx += 1
                if need_camera_2d_box:
                    camera_2d_box = cam_out[next_idx]; next_idx += 1
                if need_camera_2d_mask:
                    camera_2d_mask = cam_out[next_idx]; next_idx += 1
                depth_logits = cam_out[next_idx]


            cam_bev_for_heads = self.camera_bev_transformer(cam_bev)
            cam_heat, cam_reg = self.camera_bev_head(cam_bev_for_heads, depth_logits)
            pred_heat, pred_reg = self._dummy_detection_outputs(imgs)

            aux = {
                'pred_heat_head_raw': pred_heat, 'pred_heat_before_calib': pred_heat,
                'pred_heat_final': pred_heat, 'pred_heat_raw': pred_heat,
                'camera_bev_heat': cam_heat, 'camera_bev_reg': cam_reg,
                'depth_logits': depth_logits,
            }
            if camera_2d_logits is not None:
                aux['camera_2d'] = camera_2d_logits
            if camera_2d_box is not None:
                aux['camera_2d_box'] = camera_2d_box
            if camera_2d_mask is not None:
                aux['camera_2d_mask'] = camera_2d_mask
            if self.camera_lidar_focus_head is not None and has_camera_lidar_focus_enabled():
                aux['camera_lidar_focus'] = self.camera_lidar_focus_head(cam_bev_for_heads)
            return pred_heat, pred_reg, aux

        need_camera_2d_logits = bool(return_aux and self.camera_2d_aux_head is not None)
        need_camera_2d_mask = bool(
            need_camera_2d_logits
            and bool(getattr(cfg.train, 'use_camera_2d_mask_aux', False))
        )
        need_camera_2d_box = bool(
            need_camera_2d_logits
            and bool(getattr(cfg.train, 'use_camera_2d_box_aux', False))
        )

        need_depth_for_cam_head = (self.camera_bev_head is not None)
        need_depth_logits = bool(
            (return_aux and has_depth_aux_enabled()) or need_depth_for_cam_head
        )

        cam_out = self.camera_encoder(
            imgs, cam2ego, intrinsics, radar=radar,
            return_camera_2d_logits=need_camera_2d_logits,
            return_camera_2d_box=need_camera_2d_box,
            return_camera_2d_mask=need_camera_2d_mask,
            return_depth_logits=need_depth_logits,
        )

        camera_2d_logits = None
        camera_2d_box = None
        camera_2d_mask = None
        depth_logits = None
        if isinstance(cam_out, tuple):
            cam_bev = cam_out[0]
            next_idx = 1
            if need_camera_2d_logits:
                camera_2d_logits = cam_out[next_idx]; next_idx += 1
            if need_camera_2d_box:
                camera_2d_box = cam_out[next_idx]; next_idx += 1
            if need_camera_2d_mask:
                camera_2d_mask = cam_out[next_idx]; next_idx += 1
            if need_depth_logits:
                depth_logits = cam_out[next_idx]
        else:
            cam_bev = cam_out


        cam_bev_for_heads = self.camera_bev_transformer(cam_bev)

        rad_bev = self.radar_encoder(radar)

        cam_bev_fusion, rad_bev_fusion, camera_keep_mask = self._apply_modality_dropout(cam_bev, rad_bev)
        fused   = self.camf(cam_bev_fusion, rad_bev_fusion)

        fused   = self.bev_neck(fused)

        fused   = self.bev_transformer(fused)


        cam_heat, cam_reg = None, None
        if self.camera_bev_head is not None:
            cam_heat, cam_reg = self.camera_bev_head(cam_bev_for_heads, depth_logits)
            if self.camera_guided_fusion is not None:
                fused = self.camera_guided_fusion(fused, cam_bev_for_heads, cam_heat)

        head_out = self.head(fused)
        pred_quality = None
        pred_verifier = None
        if isinstance(head_out, tuple) and len(head_out) == 4:
            pred_heat_raw, pred_reg, pred_quality, pred_verifier = head_out
        elif isinstance(head_out, tuple) and len(head_out) == 3:
            pred_heat_raw, pred_reg, pred_quality = head_out
        else:
            pred_heat_raw, pred_reg = head_out
            pred_quality = None

        pred_heat = pred_heat_raw

        if cam_heat is not None:
            use_cam_score_fusion = bool(getattr(cfg.train, 'use_camera_bev_score_fusion', True))
            use_cam_score_fusion_train = bool(getattr(
                cfg.train, 'use_camera_bev_score_fusion_during_train', False
            ))

            if use_cam_score_fusion and ((not self.training) or use_cam_score_fusion_train):
                w = float(getattr(cfg.train, 'camera_bev_score_fusion_weight', 0.25))
                if abs(w) > 1e-12:
                    cw = self._camera_score_class_weights(cam_heat.device, cam_heat.dtype)
                    cam_heat_weighted = cam_heat * cw
                    if self.training and camera_keep_mask is not None:
                        pred_heat = pred_heat + w * cam_heat_weighted * camera_keep_mask.to(dtype=cam_heat.dtype)
                    else:
                        pred_heat = pred_heat + w * cam_heat_weighted

        small_heat = None
        if self.small_object_head is not None:
            small_heat = self.small_object_head(cam_bev_for_heads)
            use_rescue_now = (
                (not self.training and bool(getattr(cfg.train, 'use_small_object_rescue_at_inference', True)))
                or bool(getattr(cfg.train, 'use_small_object_rescue_during_train', False))
            )
            if use_rescue_now:
                mask = self._small_class_mask(small_heat.device, small_heat.dtype)
                w = float(getattr(cfg.train, 'small_object_rescue_weight', 0.20))
                pred_heat = pred_heat + w * small_heat * mask

        pred_heat_for_loss = pred_heat

        if not self.training:
            pred_heat = self._apply_quality_score(pred_heat, pred_quality)
            pred_heat = self._apply_candidate_verifier_score(pred_heat, pred_verifier)

        if return_aux:
            aux = {}


            aux['pred_heat_head_raw'] = pred_heat_raw
            aux['pred_heat_before_calib'] = pred_heat_for_loss
            aux['pred_heat_final'] = pred_heat
            aux['pred_heat_raw'] = pred_heat_for_loss
            if pred_quality is not None:
                aux['quality'] = pred_quality
            if pred_verifier is not None:
                aux['candidate_verifier'] = pred_verifier
            if self.lidar_aux_head is not None:
                aux['lidar_occ'] = self.lidar_aux_head(fused)
            if self.camera_lidar_focus_head is not None:
                aux['camera_lidar_focus'] = self.camera_lidar_focus_head(cam_bev_for_heads)
            if camera_2d_logits is not None:
                aux['camera_2d'] = camera_2d_logits
            if camera_2d_box is not None:
                aux['camera_2d_box'] = camera_2d_box
            if camera_2d_mask is not None:
                aux['camera_2d_mask'] = camera_2d_mask
            if depth_logits is not None:
                aux['depth_logits'] = depth_logits
            if cam_heat is not None and cam_reg is not None:
                aux['camera_bev_heat'] = cam_heat
                aux['camera_bev_reg'] = cam_reg
            if small_heat is not None:
                aux['small_object_heat'] = small_heat
            return pred_heat, pred_reg, aux

        return pred_heat, pred_reg
