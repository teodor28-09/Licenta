import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from torch.utils.checkpoint import checkpoint
from config import cfg


# -----------------------------------------------------------------------------
# Name: _inverse_3x3_exportable
# Type: Function
# Description: Inverts 3x3 matrices using an explicit adjugate formula so ONNX export does not depend on aten::linalg_inv.
# -----------------------------------------------------------------------------
def _inverse_3x3_exportable(m: torch.Tensor) -> torch.Tensor:

    a = m[..., 0, 0]
    b = m[..., 0, 1]
    c = m[..., 0, 2]
    d = m[..., 1, 0]
    e = m[..., 1, 1]
    f = m[..., 1, 2]
    g = m[..., 2, 0]
    h = m[..., 2, 1]
    i = m[..., 2, 2]

    A = e * i - f * h
    B = f * g - d * i
    C = d * h - e * g
    D = c * h - b * i
    E = a * i - c * g
    F = b * g - a * h
    G = b * f - c * e
    H = c * d - a * f
    I = a * e - b * d

    det = a * A + b * B + c * C
    eps = 1e-8
    det_safe = torch.where(
        det.abs() < eps,
        torch.where(det >= 0, torch.full_like(det, eps), torch.full_like(det, -eps)),
        det,
    )

    row0 = torch.stack([A, D, G], dim=-1)
    row1 = torch.stack([B, E, H], dim=-1)
    row2 = torch.stack([C, F, I], dim=-1)
    adj = torch.stack([row0, row1, row2], dim=-2)
    return adj / det_safe.unsqueeze(-1).unsqueeze(-1)


# -----------------------------------------------------------------------------
# Name: _inverse_rigid_4x4_exportable
# Type: Function
# Description: Inverts a rigid camera-to-ego transform using R^T and -R^T t, avoiding unsupported matrix-inverse operators during ONNX export.
# -----------------------------------------------------------------------------
def _inverse_rigid_4x4_exportable(transform: torch.Tensor) -> torch.Tensor:

    rotation = transform[..., :3, :3]
    translation = transform[..., :3, 3:4]
    rotation_t = rotation.transpose(-1, -2)
    inverse_translation = -(rotation_t @ translation)

    top = torch.cat([rotation_t, inverse_translation], dim=-1)
    zero_xyz = torch.zeros_like(transform[..., 3:4, :3])
    one = torch.ones_like(transform[..., 3:4, 3:4])
    bottom = torch.cat([zero_xyz, one], dim=-1)
    return torch.cat([top, bottom], dim=-2)


# -----------------------------------------------------------------------------
# Name: FPN
# Type: Class
# Description: Builds a feature pyramid for the camera backbone so multi-scale image features can feed depth, semantic, and BEV heads.
# -----------------------------------------------------------------------------
class FPN(nn.Module):

    # -----------------------------------------------------------------------------
    # Name: FPN.__init__
    # Type: Method
    # Description: Initializes FPN with the layers, buffers, or state needed by camera branch that extracts image features, predicts depth, and lifts them into BEV.
    # -----------------------------------------------------------------------------
    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        self.laterals = nn.ModuleList([nn.Conv2d(c, out_channels, 1) for c in in_channels_list])
        self.outputs = nn.ModuleList([nn.Conv2d(out_channels, out_channels, 3, padding=1) for _ in in_channels_list])

    # -----------------------------------------------------------------------------
    # Name: FPN.forward
    # Type: Method
    # Description: Runs FPN on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, feats):
        laterals = [l(f) for l, f in zip(self.laterals, feats)]
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[-2:], mode='nearest'
            )
        return [o(l) for o, l in zip(self.outputs, laterals)]


# -----------------------------------------------------------------------------
# Name: DepthNet
# Type: Class
# Description: Predicts depth distributions and context features for lifting camera features into BEV.
# -----------------------------------------------------------------------------
class DepthNet(nn.Module):

    # -----------------------------------------------------------------------------
    # Name: DepthNet.__init__
    # Type: Method
    # Description: Initializes DepthNet with the layers, buffers, or state needed by camera branch that extracts image features, predicts depth, and lifts them into BEV.
    # -----------------------------------------------------------------------------
    def __init__(self, in_channels, depth_bins, context_channels):
        super().__init__()
        ch = int(getattr(cfg.camera, "depth_net_channels", 256))
        ch = max(128, ch)
        n_blocks = int(getattr(cfg.camera, "depth_net_blocks", 3))
        dropout = float(getattr(cfg.camera, "depth_net_dropout", 0.05))

        self.stem = nn.Sequential(
            ConvGNAct(in_channels, ch, 3, 1),
            ConvGNAct(ch, ch, 3, 1),
        )

        trunk = []
        for _ in range(max(1, n_blocks)):
            trunk.append(ResidualConvBlock(ch))
        self.trunk = nn.Sequential(*trunk)

        self.ctx_d1 = ConvGNAct(ch, ch, 3, 1, d=1)
        self.ctx_d2 = ConvGNAct(ch, ch, 3, 2, d=2)
        self.ctx_d4 = ConvGNAct(ch, ch, 3, 4, d=4)
        self.ctx_fuse = ConvGNAct(ch * 3, ch, 1, 0)

        self.depth_head = nn.Sequential(
            ConvGNAct(ch, ch, 3, 1),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(ch, depth_bins, 1),
        )
        self.context_head = nn.Sequential(
            ConvGNAct(ch, ch, 3, 1),
            nn.Conv2d(ch, context_channels, 1),
        )

    # -----------------------------------------------------------------------------
    # Name: DepthNet.forward
    # Type: Method
    # Description: Runs DepthNet on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, x):
        x = self.stem(x)
        x = self.trunk(x)
        x = self.ctx_fuse(torch.cat([self.ctx_d1(x), self.ctx_d2(x), self.ctx_d4(x)], dim=1))
        depth = self.depth_head(x)
        context = self.context_head(x)
        depth = torch.nan_to_num(depth, nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30.0, 30.0)
        context = torch.nan_to_num(context, nan=0.0, posinf=100.0, neginf=-100.0).clamp(-100.0, 100.0)
        return depth, context


# -----------------------------------------------------------------------------
# Name: ConvGNAct
# Type: Class
# Description: Provides a Conv2d + GroupNorm + activation block used for stable small-batch training.
# -----------------------------------------------------------------------------
class ConvGNAct(nn.Module):

    # -----------------------------------------------------------------------------
    # Name: ConvGNAct.__init__
    # Type: Method
    # Description: Initializes ConvGNAct with the layers, buffers, or state needed by camera branch that extracts image features, predicts depth, and lifts them into BEV.
    # -----------------------------------------------------------------------------
    def __init__(self, c1: int, c2: int, k: int = 3, p: int = 1, d: int = 1, s: int = 1):
        super().__init__()

        groups = 32 if c2 % 32 == 0 else 16 if c2 % 16 == 0 else 8 if c2 % 8 == 0 else 1
        self.net = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=k, stride=s, padding=p, dilation=d, bias=False),
            nn.GroupNorm(groups, c2),
            nn.SiLU(inplace=True),
        )

    # -----------------------------------------------------------------------------
    # Name: ConvGNAct.forward
    # Type: Method
    # Description: Runs ConvGNAct on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# -----------------------------------------------------------------------------
# Name: ResidualConvBlock
# Type: Class
# Description: Adds residual convolutional refinement while keeping feature size unchanged.
# -----------------------------------------------------------------------------
class ResidualConvBlock(nn.Module):

    # -----------------------------------------------------------------------------
    # Name: ResidualConvBlock.__init__
    # Type: Method
    # Description: Initializes ResidualConvBlock with the layers, buffers, or state needed by camera branch that extracts image features, predicts depth, and lifts them into BEV.
    # -----------------------------------------------------------------------------
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = ConvGNAct(channels, channels, 3, 1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(32 if channels % 32 == 0 else 16 if channels % 16 == 0 else 8 if channels % 8 == 0 else 1, channels),
        )
        self.act = nn.ReLU(inplace=True)

    # -----------------------------------------------------------------------------
    # Name: ResidualConvBlock.forward
    # Type: Method
    # Description: Runs ResidualConvBlock on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


# -----------------------------------------------------------------------------
# Name: ResidualDilatedBlock
# Type: Class
# Description: Expands local context with dilated convolutions without reducing BEV or image resolution.
# -----------------------------------------------------------------------------
class ResidualDilatedBlock(nn.Module):

    # -----------------------------------------------------------------------------
    # Name: ResidualDilatedBlock.__init__
    # Type: Method
    # Description: Initializes ResidualDilatedBlock with the layers, buffers, or state needed by camera branch that extracts image features, predicts depth, and lifts them into BEV.
    # -----------------------------------------------------------------------------
    def __init__(self, channels: int, dilation: int = 2):
        super().__init__()
        d = max(1, int(dilation))
        groups = 32 if channels % 32 == 0 else 16 if channels % 16 == 0 else 8 if channels % 8 == 0 else 1
        self.net = nn.Sequential(
            ConvGNAct(channels, channels, 3, d, d=d),
            nn.Conv2d(channels, channels, 3, padding=d, dilation=d, bias=False),
            nn.GroupNorm(groups, channels),
        )
        self.act = nn.SiLU(inplace=True)

    # -----------------------------------------------------------------------------
    # Name: ResidualDilatedBlock.forward
    # Type: Method
    # Description: Runs ResidualDilatedBlock on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


# -----------------------------------------------------------------------------
# Name: CameraSemanticHead
# Type: Class
# Description: Predicts 2D class, mask, and box cues that guide the camera semantic bridge before BEV fusion.
# -----------------------------------------------------------------------------
class CameraSemanticHead(nn.Module):

    # -----------------------------------------------------------------------------
    # Name: CameraSemanticHead.__init__
    # Type: Method
    # Description: Initializes CameraSemanticHead with the layers, buffers, or state needed by camera branch that extracts image features, predicts depth, and lifts them into BEV.
    # -----------------------------------------------------------------------------
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        hidden = int(getattr(cfg.camera, "camera_semantic_hidden", 192))
        hidden = max(64, hidden)
        dropout = float(getattr(cfg.camera, "camera_semantic_dropout", 0.05))
        self.num_classes = int(num_classes)
        self.objectness_weight = float(getattr(cfg.camera, "camera_semantic_objectness_weight", 0.0))

        self.stem = nn.Sequential(
            ConvGNAct(in_channels, hidden, 3, 1),
            ResidualConvBlock(hidden),
            ResidualConvBlock(hidden),
        )

        self.ctx1 = ConvGNAct(hidden, hidden, 3, 1, d=1)
        self.ctx2 = ConvGNAct(hidden, hidden, 3, 2, d=2)
        self.ctx3 = ConvGNAct(hidden, hidden, 3, 3, d=3)

        self.fuse = nn.Sequential(
            nn.Conv2d(hidden * 3, hidden, kernel_size=1, bias=False),
            nn.GroupNorm(32 if hidden % 32 == 0 else 16 if hidden % 16 == 0 else 8 if hidden % 8 == 0 else 1, hidden),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout),
        )

        self.objectness = nn.Sequential(
            nn.Conv2d(hidden, hidden // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden // 2, 1, kernel_size=1),
        )
        self.classifier = nn.Conv2d(hidden, self.num_classes, kernel_size=1)


        self.mask_head = nn.Sequential(
            ConvGNAct(hidden, hidden, 3, 1),
            ResidualConvBlock(hidden),
            ConvGNAct(hidden, hidden // 2, 3, 1),
            nn.Conv2d(hidden // 2, 1, kernel_size=1),
        )


        self.box_regressor = nn.Sequential(
            ConvGNAct(hidden, hidden, 3, 1),
            nn.Conv2d(hidden, 4, kernel_size=1),
        )

        nn.init.constant_(self.objectness[-1].bias, -4.6)
        nn.init.constant_(self.classifier.bias, float(getattr(cfg.camera, "camera_semantic_init_bias", -4.6)))
        nn.init.constant_(self.mask_head[-1].bias, -4.0)
        nn.init.zeros_(self.box_regressor[-1].weight)
        with torch.no_grad():
            self.box_regressor[-1].bias[:] = torch.tensor([0.0, 0.0, -1.9, -1.9])

    # -----------------------------------------------------------------------------
    # Name: CameraSemanticHead.forward
    # Type: Method
    # Description: Runs CameraSemanticHead on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, x: torch.Tensor, return_box: bool = False, return_mask: bool = False):

        x = self.stem(x)
        feat = self.fuse(torch.cat([self.ctx1(x), self.ctx2(x), self.ctx3(x)], dim=1))
        cls_logits = self.classifier(feat)
        obj_logits = self.objectness(feat)

        if self.objectness_weight > 0.0:
            logits = cls_logits + self.objectness_weight * obj_logits
        else:
            logits = cls_logits
        logits = torch.nan_to_num(logits, nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30.0, 30.0)
        outputs = [logits]
        if return_box:
            box_raw = self.box_regressor(feat)
            box_raw = torch.nan_to_num(box_raw, nan=0.0, posinf=20.0, neginf=-20.0).clamp(-20.0, 20.0)
            outputs.append(box_raw)
        if return_mask:
            mask_logits = self.mask_head(feat)
            mask_logits = torch.nan_to_num(mask_logits, nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30.0, 30.0)
            outputs.append(mask_logits)
        if len(outputs) == 1:
            return outputs[0]
        return tuple(outputs)


# -----------------------------------------------------------------------------
# Name: LSSBEVEncoder
# Type: Class
# Description: Lifts image context through predicted depth bins and splats it into the camera BEV representation.
# -----------------------------------------------------------------------------
class LSSBEVEncoder(nn.Module):

    # -----------------------------------------------------------------------------
    # Name: LSSBEVEncoder.__init__
    # Type: Method
    # Description: Initializes LSSBEVEncoder with the layers, buffers, or state needed by camera branch that extracts image features, predicts depth, and lifts them into BEV.
    # -----------------------------------------------------------------------------
    def __init__(self, context_channels=None, out_channels=None):
        super().__init__()
        cc = cfg.camera
        self.x_bound = cc.x_bound
        self.y_bound = cc.y_bound
        self.d_bound = cc.d_bound

        self.bev_h = int((cc.x_bound[1] - cc.x_bound[0]) / cc.x_bound[2])
        self.bev_w = int((cc.y_bound[1] - cc.y_bound[0]) / cc.y_bound[2])

        self.context_channels = int(context_channels if context_channels is not None else cc.lss_out_channels)
        self.out_channels = int(out_channels if out_channels is not None else cc.bev_channels)

        ds = torch.arange(cc.d_bound[0], cc.d_bound[1], cc.d_bound[2])
        self.D = len(ds)
        self.register_buffer('ds', ds)


        _bev_grp = 32 if self.out_channels % 32 == 0 else 16 if self.out_channels % 16 == 0 else 8 if self.out_channels % 8 == 0 else 1
        self.bev_compress = nn.Sequential(
            nn.Conv2d(self.context_channels, self.out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_bev_grp, self.out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_bev_grp, self.out_channels),
            nn.SiLU(inplace=True),
        )

    # -----------------------------------------------------------------------------
    # Name: LSSBEVEncoder.forward
    # Type: Method
    # Description: Runs LSSBEVEncoder on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, depth_logits, context, cam2ego, intrinsics, img_hw=None):

        B, N, D, H, W = depth_logits.shape
        C = context.shape[2]

        if img_hw is None:
            img_hw = (H, W)

        depth = depth_logits.softmax(dim=2)
        voxel = (depth.unsqueeze(3) * context.unsqueeze(2)).reshape(B * N, D, C, H, W)

        bev = self._splat(voxel, cam2ego, intrinsics, B, N, D, C, H, W, img_hw)
        return self.bev_compress(bev)

    # -----------------------------------------------------------------------------
    # Name: LSSBEVEncoder._splat
    # Type: Method
    # Description: Handles splat as an internal helper for camera branch that extracts image features, predicts depth, and lifts them into BEV.
    # -----------------------------------------------------------------------------
    def _splat(self, voxel, cam2ego, intrinsics, B, N, D, C, H, W, img_hw):
        device = voxel.device
        scatter_dtype = voxel.dtype
        geom_dtype = torch.float32

        img_h, img_w = img_hw
        us = (torch.arange(W, device=device, dtype=geom_dtype) + 0.5) * (float(img_w) / float(W))
        vs = (torch.arange(H, device=device, dtype=geom_dtype) + 0.5) * (float(img_h) / float(H))
        vs_g, us_g = torch.meshgrid(vs, us, indexing='ij')

        ds = self.ds.to(device=device, dtype=geom_dtype)
        us_e = us_g.unsqueeze(0).expand(D, H, W) * ds[:, None, None]
        vs_e = vs_g.unsqueeze(0).expand(D, H, W) * ds[:, None, None]
        ds_e = ds[:, None, None].expand(D, H, W)
        ones = torch.ones(D, H, W, device=device, dtype=geom_dtype)
        pts_h = torch.stack([us_e, vs_e, ds_e, ones], dim=-1).reshape(-1, 4).T

        bev_flat = torch.zeros(B, C, self.bev_h * self.bev_w, device=device, dtype=scatter_dtype)
        bev_cnt = torch.zeros(B, 1, self.bev_h * self.bev_w, device=device, dtype=scatter_dtype)

        for b in range(B):
            for n in range(N):
                K_inv = _inverse_3x3_exportable(intrinsics[b, n].to(dtype=geom_dtype))
                K_inv_4 = torch.eye(4, device=device, dtype=geom_dtype)
                K_inv_4[:3, :3] = K_inv
                E = cam2ego[b, n].to(dtype=geom_dtype)

                pts_ego = (E @ K_inv_4 @ pts_h)[:3].T

                xi = ((pts_ego[:, 0] - self.x_bound[0]) / self.x_bound[2]).long()
                yi = ((pts_ego[:, 1] - self.y_bound[0]) / self.y_bound[2]).long()
                valid = (xi >= 0) & (xi < self.bev_h) & (yi >= 0) & (yi < self.bev_w)

                flat_idx = (xi * self.bev_w + yi).clamp(0, self.bev_h * self.bev_w - 1)
                flat_idx[~valid] = 0

                feat = voxel[b * N + n].permute(0, 2, 3, 1).reshape(D * H * W, C).contiguous()
                feat = feat.masked_fill((~valid).unsqueeze(1), 0.0)

                bev_flat[b].scatter_add_(
                    1,
                    flat_idx.unsqueeze(0).expand(C, -1),
                    feat.T.to(dtype=scatter_dtype).contiguous(),
                )
                bev_cnt[b, 0].scatter_add_(0, flat_idx, valid.to(dtype=scatter_dtype))

        bev = bev_flat / bev_cnt.clamp(min=1.0)
        return bev.reshape(B, C, self.bev_h, self.bev_w)


# -----------------------------------------------------------------------------
# Name: CameraBEVBackbone
# Type: Class
# Description: Refines lifted camera BEV features before they are used by camera-only heads or fusion.
# -----------------------------------------------------------------------------
class CameraBEVBackbone(nn.Module):

    # -----------------------------------------------------------------------------
    # Name: CameraBEVBackbone.__init__
    # Type: Method
    # Description: Initializes CameraBEVBackbone with the layers, buffers, or state needed by camera branch that extracts image features, predicts depth, and lifts them into BEV.
    # -----------------------------------------------------------------------------
    def __init__(self, channels: int):
        super().__init__()
        hidden = int(getattr(cfg.camera, "camera_bev_backbone_channels", 96))
        hidden = max(channels, hidden)
        n_blocks = int(getattr(cfg.camera, "camera_bev_backbone_blocks", 2))
        dilations = getattr(cfg.camera, "camera_bev_backbone_dilations", [1, 2, 4])
        if isinstance(dilations, str):
            dilations = [int(x) for x in dilations.replace(";", ",").split(",") if x.strip()]
        if not dilations:
            dilations = [1, 2, 4]

        self.in_proj = ConvGNAct(channels, hidden, 3, 1)
        self.local = nn.Sequential(*[ResidualConvBlock(hidden) for _ in range(max(1, n_blocks))])

        self.down = ConvGNAct(hidden, hidden, 3, 1, s=2)
        self.context = nn.Sequential(*[ResidualDilatedBlock(hidden, d) for d in dilations])

        groups = 32 if hidden % 32 == 0 else 16 if hidden % 16 == 0 else 8 if hidden % 8 == 0 else 1
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden * 2, hidden, 3, padding=1, bias=False),
            nn.GroupNorm(groups, hidden),
            nn.SiLU(inplace=True),
            ResidualConvBlock(hidden),
            nn.Conv2d(hidden, channels, 1),
        )


        init_scale = float(getattr(cfg.camera, "camera_bev_backbone_residual_init", 0.20))
        init_scale = max(1e-4, min(0.95, init_scale))

        self.residual_alpha = nn.Parameter(torch.tensor(float(torch.logit(torch.tensor(init_scale)))))

    # -----------------------------------------------------------------------------
    # Name: CameraBEVBackbone.forward
    # Type: Method
    # Description: Runs CameraBEVBackbone on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[-2:]
        local = self.local(self.in_proj(x))
        ctx = self.context(self.down(local))
        ctx = F.interpolate(ctx, size=(H, W), mode='bilinear', align_corners=False)
        delta = self.fuse(torch.cat([local, ctx], dim=1))
        delta = torch.nan_to_num(delta, nan=0.0, posinf=100.0, neginf=-100.0).clamp(-100.0, 100.0)
        return x + torch.sigmoid(self.residual_alpha).to(dtype=x.dtype) * delta


# -----------------------------------------------------------------------------
# Name: CameraEncoder
# Type: Class
# Description: Combines image backbone, depth prediction, semantic cues, and LSS lifting for the camera branch.
# -----------------------------------------------------------------------------
class CameraEncoder(nn.Module):

    # -----------------------------------------------------------------------------
    # Name: CameraEncoder.__init__
    # Type: Method
    # Description: Initializes CameraEncoder with the layers, buffers, or state needed by camera branch that extracts image features, predicts depth, and lifts them into BEV.
    # -----------------------------------------------------------------------------
    def __init__(self):
        super().__init__()
        cc = cfg.camera

        if cc.backbone == "resnet18":
            weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if cc.pretrained else None
            backbone = tvm.resnet18(weights=weights)
            fpn_in_channels = [128, 256, 512]
        elif cc.backbone == "resnet34":
            weights = tvm.ResNet34_Weights.IMAGENET1K_V1 if cc.pretrained else None
            backbone = tvm.resnet34(weights=weights)
            fpn_in_channels = [128, 256, 512]
        elif cc.backbone == "resnet50":
            weights = tvm.ResNet50_Weights.IMAGENET1K_V1 if cc.pretrained else None
            backbone = tvm.resnet50(weights=weights)
            fpn_in_channels = [512, 1024, 2048]
        else:
            raise ValueError(f"Unknown backbone: {cc.backbone}. Choose resnet18, resnet34 or resnet50.")

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.fpn = FPN(fpn_in_channels, cc.fpn_out_channels)

        D = int((cc.d_bound[1] - cc.d_bound[0]) / cc.d_bound[2])
        self.use_radar_depth_hint = bool(getattr(cc, 'use_radar_depth_hint', True))
        self.radar_depth_hint_channels = int(getattr(cc, 'radar_depth_hint_channels', 2)) if self.use_radar_depth_hint else 0
        if self.radar_depth_hint_channels != 2 and self.use_radar_depth_hint:
            raise ValueError("radar_depth_hint_channels must be 2: depth_norm + mask")

        depth_in_channels = cc.fpn_out_channels + self.radar_depth_hint_channels
        self.depth_net = DepthNet(depth_in_channels, D, cc.lss_out_channels)
        self.bev_encoder = LSSBEVEncoder(context_channels=cc.lss_out_channels, out_channels=cc.bev_channels)


        self.use_camera_semantic_bridge = bool(getattr(cc, 'use_camera_semantic_bridge', True))
        semantic_classes = list(getattr(cfg.train, 'camera_2d_aux_classes', []))
        self.num_semantic_classes = len(semantic_classes)
        self.semantic_bridge_channels = int(getattr(cc, 'camera_semantic_bridge_channels', 32))
        self.detach_depth_for_semantic_bridge = bool(getattr(cc, 'camera_semantic_bridge_detach_depth', False))
        self.semantic_bridge_gate = bool(getattr(cc, 'camera_semantic_bridge_gate', True))
        self.semantic_bridge_min_prob = float(getattr(cc, 'camera_semantic_bridge_min_prob', 0.12))
        self.semantic_bridge_gate_sharpness = float(getattr(cc, 'camera_semantic_bridge_gate_sharpness', 12.0))
        self.semantic_bridge_use_mask = bool(getattr(cc, 'camera_semantic_bridge_use_mask', True))
        self.semantic_bridge_mask_weight = float(getattr(cc, 'camera_semantic_bridge_mask_weight', 0.50))


        self.semantic_bridge_compact_mask = bool(getattr(cc, 'camera_semantic_bridge_compact_mask', True))
        self.semantic_bridge_mask_thr = float(getattr(cc, 'camera_semantic_bridge_mask_thr', 0.35))
        self.semantic_bridge_mask_sharpness = float(getattr(cc, 'camera_semantic_bridge_mask_sharpness', 12.0))
        self.semantic_bridge_local_gate = bool(getattr(cc, 'camera_semantic_bridge_local_gate', True))
        self.semantic_bridge_local_kernel = int(getattr(cc, 'camera_semantic_bridge_local_kernel', 5))
        self.semantic_bridge_gate_floor = float(getattr(cc, 'camera_semantic_bridge_gate_floor', 0.10))

        self.semantic_head = None
        self.semantic_embed = None
        self.semantic_bev_encoder = None
        self.semantic_bev_fuse = None

        if self.num_semantic_classes > 0:
            self.semantic_head = CameraSemanticHead(cc.fpn_out_channels, self.num_semantic_classes)

        if self.num_semantic_classes > 0 and self.semantic_head is not None:

            _sem_ch = self.semantic_bridge_channels
            _sem_grp = 16 if _sem_ch % 16 == 0 else 8 if _sem_ch % 8 == 0 else 1
            self.semantic_embed = nn.Sequential(
                nn.Conv2d(self.num_semantic_classes, _sem_ch, kernel_size=1),
                nn.GroupNorm(_sem_grp, _sem_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(_sem_ch, _sem_ch, kernel_size=3, padding=1),
                nn.GroupNorm(_sem_grp, _sem_ch),
                nn.ReLU(inplace=True),
            )
            self.semantic_bev_encoder = LSSBEVEncoder(
                context_channels=self.semantic_bridge_channels,
                out_channels=self.semantic_bridge_channels,
            )
            _bev_ch = cc.bev_channels
            _bev_grp = 32 if _bev_ch % 32 == 0 else 16 if _bev_ch % 16 == 0 else 8 if _bev_ch % 8 == 0 else 1
            self.semantic_bev_fuse = nn.Sequential(
                nn.Conv2d(cc.bev_channels + self.semantic_bridge_channels, cc.bev_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(_bev_grp, cc.bev_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(cc.bev_channels, cc.bev_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(_bev_grp, cc.bev_channels),
                nn.ReLU(inplace=True),
            )

        self.camera_bev_backbone = (
            CameraBEVBackbone(cc.bev_channels)
            if bool(getattr(cc, 'use_camera_bev_backbone', True))
            else nn.Identity()
        )

    # -----------------------------------------------------------------------------
    # Name: CameraEncoder._maybe_checkpoint
    # Type: Method
    # Description: Handles checkpoint data so training, validation, or inference can resume safely.
    # -----------------------------------------------------------------------------
    def _maybe_checkpoint(self, module, *args):

        if self.training and bool(getattr(cfg.train, 'use_gradient_checkpointing', False)):
            return checkpoint(module, *args, use_reentrant=False)
        return module(*args)


    # -----------------------------------------------------------------------------
    # Name: CameraEncoder.forward_camera_2d_logits
    # Type: Method
    # Description: Handles forward camera 2D logits as an internal helper for camera branch that extracts image features, predicts depth, and lifts them into BEV.
    # -----------------------------------------------------------------------------
    def forward_camera_2d_logits(self, imgs, return_box: bool = False, return_mask: bool = False):

        B, N, C, H, W = imgs.shape
        x = imgs.reshape(B * N, C, H, W)

        x = self._maybe_checkpoint(self.stem, x)
        c1 = self._maybe_checkpoint(self.layer1, x)
        c2 = self._maybe_checkpoint(self.layer2, c1)
        c3 = self._maybe_checkpoint(self.layer3, c2)
        c4 = self._maybe_checkpoint(self.layer4, c3)
        fpn_feats = self.fpn([c2, c3, c4])
        feat_semantic = fpn_feats[0]

        if self.semantic_head is None:
            fH, fW = feat_semantic.shape[-2:]
            logits = imgs.new_zeros((B, N, 0, fH, fW))
            outputs = [logits]
            if return_box:
                outputs.append(imgs.new_zeros((B, N, 4, fH, fW)))
            if return_mask:
                outputs.append(imgs.new_zeros((B, N, 1, fH, fW)))
            return tuple(outputs) if len(outputs) > 1 else logits

        sem_out = self.semantic_head(feat_semantic, return_box=return_box, return_mask=return_mask)
        if not isinstance(sem_out, tuple):
            sem_out = (sem_out,)
        sem_logits_flat = sem_out[0]
        fH, fW = sem_logits_flat.shape[-2:]
        outputs = [sem_logits_flat.reshape(B, N, self.num_semantic_classes, fH, fW).contiguous()]
        next_idx = 1
        if return_box:
            box_raw_flat = sem_out[next_idx]; next_idx += 1
            outputs.append(box_raw_flat.reshape(B, N, 4, fH, fW).contiguous())
        if return_mask:
            mask_logits_flat = sem_out[next_idx]; next_idx += 1
            outputs.append(mask_logits_flat.reshape(B, N, 1, fH, fW).contiguous())
        return tuple(outputs) if len(outputs) > 1 else outputs[0]

    # -----------------------------------------------------------------------------
    # Name: CameraEncoder.forward_camera_2d_outputs
    # Type: Method
    # Description: Handles forward camera 2D outputs as an internal helper for camera branch that extracts image features, predicts depth, and lifts them into BEV.
    # -----------------------------------------------------------------------------
    def forward_camera_2d_outputs(self, imgs):
        return self.forward_camera_2d_logits(imgs, return_box=True, return_mask=True)

    # -----------------------------------------------------------------------------
    # Name: CameraEncoder.forward_depth_logits
    # Type: Method
    # Description: Handles forward depth logits as an internal helper for camera branch that extracts image features, predicts depth, and lifts them into BEV.
    # -----------------------------------------------------------------------------
    def forward_depth_logits(self, imgs, cam2ego, intrinsics, radar=None):

        B, N, C, H, W = imgs.shape
        x = imgs.reshape(B * N, C, H, W)

        x = self._maybe_checkpoint(self.stem, x)
        c1 = self._maybe_checkpoint(self.layer1, x)
        c2 = self._maybe_checkpoint(self.layer2, c1)
        c3 = self._maybe_checkpoint(self.layer3, c2)
        c4 = self._maybe_checkpoint(self.layer4, c3)

        fpn_feats = self.fpn([c2, c3, c4])

        feat_depth = fpn_feats[0]
        feat_depth = feat_depth + F.interpolate(fpn_feats[1], size=feat_depth.shape[-2:], mode='nearest')
        feat_depth = feat_depth + F.interpolate(fpn_feats[2], size=feat_depth.shape[-2:], mode='nearest')
        _, _, fH, fW = feat_depth.shape

        depth_input = feat_depth
        if self.use_radar_depth_hint:
            radar_hint = self._build_radar_depth_hint(
                radar=radar,
                cam2ego=cam2ego,
                intrinsics=intrinsics,
                feat_h=fH,
                feat_w=fW,
                img_hw=(H, W),
                dtype=feat_depth.dtype,
            )
            radar_hint = radar_hint.reshape(B * N, 2, fH, fW).contiguous()
            depth_input = torch.cat([feat_depth, radar_hint], dim=1)

        depth, _context = self._maybe_checkpoint(self.depth_net, depth_input)
        _, D, fH, fW = depth.shape
        return depth.reshape(B, N, D, fH, fW).contiguous()

    # -----------------------------------------------------------------------------
    # Name: CameraEncoder._build_radar_depth_hint
    # Type: Method
    # Description: Projects radar into each camera and builds two sparse maps: channel 0: normalized depth in [0, 1]; channel 1: valid radar-point mask for camera branch that extracts image features, predicts depth, and lifts them into BEV.
    # -----------------------------------------------------------------------------
    def _build_radar_depth_hint(self, radar, cam2ego, intrinsics, feat_h: int, feat_w: int, img_hw, dtype):


        B, N = cam2ego.shape[:2]
        device = cam2ego.device
        out = torch.zeros(B, N, 2, feat_h, feat_w, device=device, dtype=dtype)

        if radar is None:
            return out

        d_min, d_max, _ = [float(v) for v in cfg.camera.d_bound]
        img_h, img_w = img_hw
        geom_dtype = torch.float32

        radar_xyz = radar[..., :3].to(device=device, dtype=geom_dtype)
        valid_pad = radar_xyz.abs().sum(dim=-1) > 1e-5

        for b in range(B):
            pts = radar_xyz[b, valid_pad[b]]
            max_hint_points = int(getattr(cfg.camera, 'radar_depth_hint_max_points', 0))
            if max_hint_points > 0 and pts.shape[0] > max_hint_points:

                dist2 = pts[:, 0] * pts[:, 0] + pts[:, 1] * pts[:, 1]
                keep = torch.topk(dist2, k=max_hint_points, largest=False).indices
                pts = pts[keep]

            if pts.numel() == 0:
                continue
            pts_h = torch.cat([pts, torch.ones(pts.shape[0], 1, device=device, dtype=geom_dtype)], dim=1)

            for n in range(N):
                try:
                    ego2cam = _inverse_rigid_4x4_exportable(cam2ego[b, n].to(dtype=geom_dtype))
                except RuntimeError:
                    continue
                pts_cam = (ego2cam @ pts_h.T).T[:, :3]
                z = pts_cam[:, 2]
                valid_z = (z > max(0.1, d_min)) & (z < d_max)
                if not bool(valid_z.any()):
                    continue

                pts_cam_v = pts_cam[valid_z]
                z_v = z[valid_z].to(dtype=geom_dtype)
                K = intrinsics[b, n].to(dtype=geom_dtype)
                uvw = (K @ pts_cam_v.T).T
                u = uvw[:, 0] / torch.clamp(uvw[:, 2], min=1e-6)
                v = uvw[:, 1] / torch.clamp(uvw[:, 2], min=1e-6)

                valid_uv = (u >= 0) & (u < float(img_w)) & (v >= 0) & (v < float(img_h))
                if not bool(valid_uv.any()):
                    continue

                u = u[valid_uv]
                v = v[valid_uv]
                z_v = z_v[valid_uv].to(dtype=geom_dtype)

                xi = torch.clamp((u / float(img_w) * float(feat_w)).long(), 0, feat_w - 1)
                yi = torch.clamp((v / float(img_h) * float(feat_h)).long(), 0, feat_h - 1)
                flat_idx = yi * feat_w + xi

                depth_flat = torch.full((feat_h * feat_w,), float('inf'), device=device, dtype=geom_dtype)
                depth_flat.scatter_reduce_(0, flat_idx, z_v, reduce='amin', include_self=True)
                mask_flat = torch.isfinite(depth_flat)
                if not bool(mask_flat.any()):
                    continue

                depth_norm = torch.zeros_like(depth_flat)
                depth_norm[mask_flat] = ((depth_flat[mask_flat] - d_min) / max(1e-6, d_max - d_min)).clamp(0.0, 1.0)
                out[b, n, 0] = depth_norm.reshape(feat_h, feat_w).to(dtype=dtype)
                out[b, n, 1] = mask_flat.reshape(feat_h, feat_w).to(dtype=dtype)

        k = int(getattr(cfg.camera, 'radar_depth_hint_dilate_kernel', 1))
        if k > 1:
            if k % 2 == 0:
                k += 1


            depth = out[:, :, 0].reshape(B * N, 1, feat_h, feat_w).to(dtype=geom_dtype)
            mask = out[:, :, 1].reshape(B * N, 1, feat_h, feat_w).to(dtype=geom_dtype)
            inf = torch.full_like(depth, 1e4)
            depth_for_min = torch.where(mask > 0.5, depth, inf)
            depth_min = -F.max_pool2d(-depth_for_min, kernel_size=k, stride=1, padding=k // 2)
            mask_dil = F.max_pool2d(mask, kernel_size=k, stride=1, padding=k // 2)
            valid = depth_min < 999.0
            depth_min = torch.where(valid, depth_min.clamp(0.0, 1.0), torch.zeros_like(depth_min))
            out[:, :, 0] = depth_min.reshape(B, N, feat_h, feat_w).to(dtype=dtype)
            out[:, :, 1] = mask_dil.reshape(B, N, feat_h, feat_w).to(dtype=dtype)

        return out

    # -----------------------------------------------------------------------------
    # Name: CameraEncoder.forward
    # Type: Method
    # Description: Runs CameraEncoder on its inputs and returns the features or predictions needed by the CARMA pipeline.
    # -----------------------------------------------------------------------------
    def forward(
        self,
        imgs,
        cam2ego,
        intrinsics,
        radar=None,
        return_2d_features: bool = False,
        return_camera_2d_logits: bool = False,
        return_camera_2d_box: bool = False,
        return_camera_2d_mask: bool = False,
        return_depth_logits: bool = False,
        return_semantic_bev: bool = False,
    ):


        B, N, C, H, W = imgs.shape
        x = imgs.reshape(B * N, C, H, W)

        x = self._maybe_checkpoint(self.stem, x)
        c1 = self._maybe_checkpoint(self.layer1, x)
        c2 = self._maybe_checkpoint(self.layer2, c1)
        c3 = self._maybe_checkpoint(self.layer3, c2)
        c4 = self._maybe_checkpoint(self.layer4, c3)

        fpn_feats = self.fpn([c2, c3, c4])

        feat_semantic = fpn_feats[0]

        feat_depth = fpn_feats[0]
        feat_depth = feat_depth + F.interpolate(fpn_feats[1], size=feat_depth.shape[-2:], mode='nearest')
        feat_depth = feat_depth + F.interpolate(fpn_feats[2], size=feat_depth.shape[-2:], mode='nearest')
        _, _, fH, fW = feat_depth.shape

        camera_2d_logits = None
        camera_2d_box = None
        camera_2d_mask = None
        bridge_mask_logits_flat = None

        need_mask_for_bridge = bool(self.use_camera_semantic_bridge and self.semantic_bridge_use_mask)
        need_semantic_logits = bool(
            self.semantic_head is not None
            and (
                return_camera_2d_logits or return_camera_2d_box or return_camera_2d_mask
                or self.use_camera_semantic_bridge or return_semantic_bev
            )
        )
        if need_semantic_logits:


            sem_out = self.semantic_head(
                feat_semantic,
                return_box=return_camera_2d_box,
                return_mask=(return_camera_2d_mask or need_mask_for_bridge),
            )
            if not isinstance(sem_out, tuple):
                sem_out = (sem_out,)
            sem_logits_flat = sem_out[0]
            next_sem_idx = 1
            if return_camera_2d_box:
                box_raw_flat = sem_out[next_sem_idx]; next_sem_idx += 1
                camera_2d_box = box_raw_flat.reshape(B, N, 4, fH, fW).contiguous()
            if return_camera_2d_mask or need_mask_for_bridge:
                mask_logits_flat = sem_out[next_sem_idx]; next_sem_idx += 1
                bridge_mask_logits_flat = mask_logits_flat
                if return_camera_2d_mask:
                    camera_2d_mask = mask_logits_flat.reshape(B, N, 1, fH, fW).contiguous()
            camera_2d_logits = sem_logits_flat.reshape(B, N, self.num_semantic_classes, fH, fW).contiguous()
        else:
            sem_logits_flat = None

        depth_input = feat_depth
        if self.use_radar_depth_hint:
            radar_hint = self._build_radar_depth_hint(
                radar=radar,
                cam2ego=cam2ego,
                intrinsics=intrinsics,
                feat_h=fH,
                feat_w=fW,
                img_hw=(H, W),
                dtype=feat_depth.dtype,
            )
            radar_hint = radar_hint.reshape(B * N, 2, fH, fW).contiguous()
            depth_input = torch.cat([feat_depth, radar_hint], dim=1)

        depth, context = self._maybe_checkpoint(self.depth_net, depth_input)
        _, D, fH, fW = depth.shape
        Cc = context.shape[1]

        depth = depth.reshape(B, N, D, fH, fW)
        context = context.reshape(B, N, Cc, fH, fW)

        cam_bev_base = self.bev_encoder(depth, context, cam2ego, intrinsics, img_hw=(H, W))
        cam_bev = cam_bev_base
        semantic_bev = None

        if self.use_camera_semantic_bridge and sem_logits_flat is not None:


            sem_prob_flat = torch.sigmoid(sem_logits_flat.float()).to(dtype=sem_logits_flat.dtype)
            obj_prob = sem_prob_flat.max(dim=1, keepdim=True).values
            if bridge_mask_logits_flat is not None and self.semantic_bridge_mask_weight > 0.0:
                mask_prob_flat = torch.sigmoid(bridge_mask_logits_flat.float()).to(dtype=sem_prob_flat.dtype)
                mask_w = float(self.semantic_bridge_mask_weight)

                if self.semantic_bridge_compact_mask:


                    sharp = max(1.0, float(self.semantic_bridge_mask_sharpness))
                    thr = float(self.semantic_bridge_mask_thr)
                    compact_gate = torch.sigmoid((mask_prob_flat - thr) * sharp)


                    if self.semantic_bridge_local_gate:
                        k = max(3, int(self.semantic_bridge_local_kernel))
                        if k % 2 == 0:
                            k += 1
                        local_max = F.max_pool2d(mask_prob_flat.float(), kernel_size=k, stride=1, padding=k // 2)
                        local_max = local_max.to(dtype=mask_prob_flat.dtype)
                        local_gate = torch.sigmoid((mask_prob_flat - (local_max - 0.03)) * sharp)
                        compact_gate = compact_gate * (0.50 + 0.50 * local_gate)

                    mask_prior = (mask_prob_flat * compact_gate).clamp(0.0, 1.0)
                else:
                    mask_prior = mask_prob_flat


                obj_prob = torch.maximum(obj_prob, mask_prior * min(1.0, max(0.0, mask_w)))
                sem_prob_flat = (sem_prob_flat * (1.0 + mask_w * mask_prior)).clamp(0.0, 1.0)
            if self.semantic_bridge_gate:
                gate = torch.sigmoid((obj_prob - self.semantic_bridge_min_prob) * self.semantic_bridge_gate_sharpness)
                gate_floor = max(0.0, min(float(self.semantic_bridge_gate_floor), 0.50))
                if gate_floor > 0.0:
                    gate = gate_floor + (1.0 - gate_floor) * gate
                sem_prob_flat = sem_prob_flat * gate
            sem_context_flat = self.semantic_embed(sem_prob_flat)
            sem_ch = sem_context_flat.shape[1]
            sem_context = sem_context_flat.reshape(B, N, sem_ch, fH, fW).contiguous()

            depth_for_sem = depth.detach() if self.detach_depth_for_semantic_bridge else depth
            semantic_bev = self.semantic_bev_encoder(depth_for_sem, sem_context, cam2ego, intrinsics, img_hw=(H, W))
            cam_bev = self.semantic_bev_fuse(torch.cat([cam_bev_base, semantic_bev], dim=1))


        cam_bev = self._maybe_checkpoint(self.camera_bev_backbone, cam_bev)

        outputs = [cam_bev]
        if return_2d_features:
            feat_2d = feat_depth.reshape(B, N, feat_depth.shape[1], feat_depth.shape[2], feat_depth.shape[3]).contiguous()
            outputs.append(feat_2d)
        if return_camera_2d_logits:
            outputs.append(camera_2d_logits)
        if return_camera_2d_box:
            outputs.append(camera_2d_box)
        if return_camera_2d_mask:
            outputs.append(camera_2d_mask)
        if return_depth_logits:
            outputs.append(depth)
        if return_semantic_bev:
            outputs.append(semantic_bev)

        if len(outputs) == 1:
            return cam_bev
        return tuple(outputs)
