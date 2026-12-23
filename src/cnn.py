"""CNN nhỏ ước lượng bản đồ mật độ: tổng bản đồ = số cá, đỉnh bản đồ = vị trí cá."""
import cv2
import numpy as np
import torch
from skimage.feature import peak_local_max
from torch import nn

STRIDE = 4          # bản đồ mật độ có kích thước 1/4 ảnh vào
SIGMA = 2.0         # độ rộng Gauss (đơn vị ô bản đồ, tức 8 px trên ảnh)
SCALE = 100.0       # nhân mật độ để hàm mất mát không quá nhỏ


def conv(i, o, s=1, d=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, d, d, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class DensityNet(nn.Module):
    """Mã hoá - giải mã kiểu U-Net rút gọn (khoảng 0,18 triệu tham số)."""

    def __init__(self, c=16):
        super().__init__()
        self.e1 = nn.Sequential(conv(3, c, 2), conv(c, c))                 # 1/2
        self.e2 = nn.Sequential(conv(c, 2 * c, 2), conv(2 * c, 2 * c))     # 1/4
        self.e3 = nn.Sequential(conv(2 * c, 4 * c, 2), conv(4 * c, 4 * c),
                                conv(4 * c, 4 * c, d=2), conv(4 * c, 4 * c, d=4))  # 1/8
        self.d2 = nn.Sequential(conv(6 * c, 2 * c), conv(2 * c, 2 * c))
        self.out = nn.Conv2d(2 * c, 1, 1)

    def forward(self, x):
        a = self.e2(self.e1(x))
        b = nn.functional.interpolate(self.e3(a), size=a.shape[-2:], mode="bilinear",
                                      align_corners=False)
        return self.out(self.d2(torch.cat([a, b], 1)))


def density_map(points, h, w):
    """Mỗi cá là một Gauss có tổng đúng bằng 1, kể cả khi sát mép."""
    m = np.zeros((h // STRIDE, w // STRIDE), np.float32)
    r = int(4 * SIGMA)
    for x, y in points:
        cx, cy = x / STRIDE - 0.5, y / STRIDE - 0.5
        x0, x1 = max(int(cx) - r, 0), min(int(cx) + r + 1, m.shape[1])
        y0, y1 = max(int(cy) - r, 0), min(int(cy) + r + 1, m.shape[0])
        if x0 >= x1 or y0 >= y1:
            continue
        gx = np.exp(-(np.arange(x0, x1) - cx) ** 2 / (2 * SIGMA ** 2))
        gy = np.exp(-(np.arange(y0, y1) - cy) ** 2 / (2 * SIGMA ** 2))
        g = np.outer(gy, gx)
        m[y0:y1, x0:x1] += g / g.sum()
    return m


def to_tensor(bgr, reference=None):
    """Chuẩn hoá theo trung bình/độ lệch chuẩn của CẢ ảnh (reference) để giảm phụ
    thuộc màu đèn; khi huấn luyện trên mảnh cắt phải truyền ảnh gốc làm reference."""
    ref = (bgr if reference is None else reference)[::4, ::4].astype(np.float32)
    x = (bgr.astype(np.float32) - ref.mean((0, 1))) / (ref.std((0, 1)) + 1e-3)
    return torch.from_numpy(x.transpose(2, 0, 1))


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = DensityNet()
    net.load_state_dict(ck["state"])
    net.eval()
    return net


@torch.inference_mode()
def predict_density(net, bgr):
    return net(to_tensor(bgr)[None])[0, 0].clamp(min=0).numpy() / SCALE


def density_points(density, min_distance=2, rel=0.35):
    """Đỉnh cục bộ cao hơn rel lần đỉnh của một con cá đơn lẻ."""
    single = 1 / (2 * np.pi * SIGMA ** 2)
    d = cv2.GaussianBlur(density, (0, 0), 0.7)
    p = peak_local_max(d, min_distance=min_distance, threshold_abs=rel * single,
                       exclude_border=False)
    return (p[:, ::-1] + 0.5) * STRIDE
