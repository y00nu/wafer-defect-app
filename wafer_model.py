"""
wafer_model.py — 모델 정의 · 전처리 · 추론 · Grad-CAM · 영역 분석

02_train_cnn.py 의 구조를 그대로 쓴다. 전처리는 01_prepare_data.py 와 같은
색 기준(0=웨이퍼 바깥, 1=정상 die, 2=불량 die)을 따른다.
"""
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

MODEL_PATH = str(Path(__file__).resolve().parent / "best_model.pt")
IMG_SIZE = 64

# 학습 로그에 출력된 순서 그대로
CLASSES = ['Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc',
           'Random', 'Scratch', 'Near-full', 'none']

# (바깥, 정상 die, 불량 die) 순서의 RGB — 01_prepare_data.py 와 동일
REF_COLORS = np.array([
    [68, 1, 84],      # 0: 웨이퍼 바깥
    [33, 145, 140],   # 1: 정상 die
    [253, 231, 37],   # 2: 불량 die
], dtype=np.float32)

# 화면 표시용 색 (모델 입력에는 REF_COLORS를 쓴다)
DISPLAY_COLORS = np.array([[238, 242, 245], [34, 181, 155], [241, 105, 81]], dtype=np.uint8)

ZONE_BOUNDS = [("중심부", 0.0, 1 / 3), ("중간부", 1 / 3, 2 / 3), ("가장자리", 2 / 3, 1.01)]


# ------------------------------------------------------------------
# 모델
# ------------------------------------------------------------------
def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class WaferCNN(nn.Module):
    def __init__(self, num_classes=len(CLASSES)):
        super().__init__()
        self.block1 = conv_block(3, 32)
        self.block2 = conv_block(32, 64)
        self.block3 = conv_block(64, 128)
        self.block4 = conv_block(128, 128)
        self.pool = nn.MaxPool2d(2)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(128, num_classes)

    def forward_features(self, x):
        x = self.pool(self.block1(x))   # 32x32
        x = self.pool(self.block2(x))   # 16x16
        x = self.pool(self.block3(x))   # 8x8
        return self.block4(x)            # 8x8 (Grad-CAM 대상층)

    def classify_features(self, x):
        return self.fc(self.drop(self.gap(x).flatten(1)))

    def forward(self, x):
        return self.classify_features(self.forward_features(x))


_MODEL = None
_DEVICE = None
_LOAD_LOCK = threading.Lock()


def load_model():
    """모델을 한 번만 읽어 재사용한다."""
    global _MODEL, _DEVICE
    if _MODEL is not None:
        return _MODEL, _DEVICE
    with _LOAD_LOCK:
        if _MODEL is None:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            m = WaferCNN().to(dev)
            ckpt = torch.load(MODEL_PATH, map_location=dev)
            state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            m.load_state_dict(state)
            m.eval()
            _MODEL, _DEVICE = m, dev
    return _MODEL, _DEVICE


# ------------------------------------------------------------------
# 전처리
# ------------------------------------------------------------------
def strip_border_lines(arr: np.ndarray, thresh: float = 0.8, max_lines: int = 2) -> np.ndarray:
    """캡처 테두리처럼 이미지 가장자리를 따라 한 줄로 길게 잡힌 선을 웨이퍼 바깥(0)으로 바꾼다.
    원형 웨이퍼는 가장자리 줄의 대부분이 바깥이므로, 80%를 넘게 채운 줄은 테두리로 본다."""
    arr = arr.copy()
    for _ in range(max_lines):
        changed = False
        for sl in (np.s_[0, :], np.s_[-1, :], np.s_[:, 0], np.s_[:, -1]):
            if (arr[sl] > 0).mean() > thresh:
                arr[sl] = 0
                changed = True
        if not changed:
            break
    return arr


def validate_wafer_array(arr):
    """분류 가능한 64×64 범주형 웨이퍼인지 검사한다."""
    if arr.shape != (IMG_SIZE, IMG_SIZE) or not np.isin(arr, [0, 1, 2]).all():
        raise ValueError("64×64의 0·1·2 웨이퍼 배열만 지원합니다.")
    if not np.any(arr > 0):
        raise ValueError("웨이퍼 내부 셀이 없습니다. 입력을 확인하세요.")


def image_to_wafer_array(img: Image.Image) -> np.ndarray:
    """기존 viridis 및 앱 표시용 RGB 팔레트를 지원한다.
    색상 허용 기준은 경험적 입력 검사이며 실제 웨이퍼 여부를 보증하지 않는다.
    """
    img = img.convert("RGBA")
    # 투명 배경은 각 팔레트의 외부 색으로 해석한다.
    rgba = np.asarray(img.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST), dtype=np.float32)
    alpha = rgba[..., 3:4] / 255.0
    candidates = []
    for palette in (REF_COLORS, DISPLAY_COLORS.astype(np.float32)):
        px = rgba[..., :3] * alpha + palette[0] * (1 - alpha)
        dist = ((px[:, :, None, :] - palette[None, None]) ** 2).sum(-1)
        err = np.sqrt(dist.min(-1))
        candidates.append((float(err.mean()), err, dist.argmin(-1).astype(np.uint8)))
    _, err, arr = min(candidates, key=lambda x: x[0])
    if float((err > 55).mean()) > 0.05:
        raise ValueError("지원 색상과 다른 픽셀이 너무 많습니다. 웨이퍼맵 원본 또는 앱 표시 색상의 이미지를 사용하세요.")
    validate_wafer_array(arr)
    return arr

def wafer_array_to_tensor(arr: np.ndarray) -> torch.Tensor:
    """3채널 원-핫 텐서 (1, 3, H, W). 입력 채널 수 m⁰ = 3이 되어
    바깥·정상·불량을 독립 채널에서 분리 학습한 가중치와 맞는다."""
    t = torch.from_numpy(np.ascontiguousarray(arr)).long()
    return F.one_hot(t, num_classes=3).permute(2, 0, 1).float().unsqueeze(0)


def wafer_array_to_display(arr: np.ndarray) -> np.ndarray:
    return DISPLAY_COLORS[arr]


def display_image(arr: np.ndarray, size: int = 384) -> Image.Image:
    return Image.fromarray(wafer_array_to_display(arr)).resize((size, size), Image.NEAREST)


# ------------------------------------------------------------------
# 추론
# ------------------------------------------------------------------
def predict(arr: np.ndarray) -> np.ndarray:
    validate_wafer_array(arr)
    model, device = load_model()
    x = wafer_array_to_tensor(arr).to(device)
    with torch.no_grad():
        return torch.softmax(model(x), dim=1)[0].cpu().numpy()


# ------------------------------------------------------------------
# Grad-CAM (block4의 8x8 feature map 기준)
# ------------------------------------------------------------------
def compute_gradcam(arr: np.ndarray, class_idx: int) -> np.ndarray:
    """마지막 블록의 Grad-CAM. 공유 모델의 hook/parameter.grad를 변경하지 않는다."""
    validate_wafer_array(arr)
    if not 0 <= class_idx < len(CLASSES):
        raise ValueError("잘못된 클래스 인덱스입니다.")
    model, device = load_model()
    with torch.enable_grad():
        x = wafer_array_to_tensor(arr).to(device)
        act = model.forward_features(x)
        logits = model.classify_features(act)
        grad, = torch.autograd.grad(logits[0, class_idx], act)
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
    cam[arr == 0] = 0.0
    peak = cam.max()
    return cam / peak if peak > 1e-12 else np.zeros_like(cam)

def _jet(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0, 1)
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], -1)


def gradcam_overlay(arr: np.ndarray, cam: np.ndarray,
                    size: int = 384, alpha: float = 0.55) -> Image.Image:
    """전처리 웨이퍼맵 위에 Grad-CAM 히트맵을 겹친 이미지 (웨이퍼 바깥은 그대로)."""
    k = size // IMG_SIZE
    base = wafer_array_to_display(arr).astype(np.float32) / 255
    base = np.repeat(np.repeat(base, k, 0), k, 1)
    inside = np.repeat(np.repeat(arr > 0, k, 0), k, 1)[..., None]
    cam_big = np.asarray(
        Image.fromarray((cam * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR),
        dtype=np.float32) / 255
    out = np.where(inside, (1 - alpha) * base + alpha * _jet(cam_big), base)
    return Image.fromarray((out * 255).astype(np.uint8))


def gradcam_focus(arr: np.ndarray, cam: np.ndarray, level: float = 0.5,
                  size: int = 384, fade: float = 0.82) -> Image.Image:
    """모델이 주목한 영역만 또렷하게, 나머지는 흐리게 보여준다.

    히트맵은 '어디가 뜨거운가'를 보여주지만 불량 die와 겹치는지는 읽기 어렵다.
    이 그림은 주목 영역 밖을 바래게 해서, 주목한 곳에 실제 불량 die가 있는지를
    바로 눈으로 확인할 수 있게 한다.
    """
    k = size // IMG_SIZE
    base = wafer_array_to_display(arr).astype(np.float32)
    hot = (cam >= level) & (arr > 0)

    faded = base + (255.0 - base) * fade              # 흰색 쪽으로 바래게
    out = np.where(hot[..., None], base, faded)

    # 주목 영역 경계를 선으로 그어 범위를 분명히
    edge = np.zeros_like(hot)
    edge[:-1, :] |= hot[:-1, :] != hot[1:, :]
    edge[:, :-1] |= hot[:, :-1] != hot[:, 1:]
    out[edge] = [43, 47, 51]

    out = np.repeat(np.repeat(out, k, 0), k, 1)
    return Image.fromarray(out.astype(np.uint8))


# ------------------------------------------------------------------
# 영역 분석 (웨이퍼 중심 기준 반지름 3등분)
# ------------------------------------------------------------------
def radial_norm(arr: np.ndarray):
    """웨이퍼 마스크와, 중심에서의 정규화 반지름(0~1)을 돌려준다."""
    mask = arr > 0
    if not mask.any():
        return mask, np.zeros_like(arr, dtype=float)
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    yy, xx = np.indices(arr.shape)
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmax = r[mask].max() or 1.0
    return mask, r / rmax


def zone_yield(arr: np.ndarray) -> list:
    """영역별 정상/불량 die 수와 수율."""
    mask, rn = radial_norm(arr)
    total_defect = int((arr == 2).sum())
    rows = []
    for name, lo, hi in ZONE_BOUNDS:
        m = mask & (rn >= lo) & (rn < hi)
        n, d = int((m & (arr == 1)).sum()), int((m & (arr == 2)).sum())
        t = n + d
        rows.append({
            "영역": name, "정상 die": n, "불량 die": d,
            "수율(%)": n / t * 100 if t else None,
            "전체 불량 중 비중(%)": d / total_defect * 100 if total_defect else 0.0,
        })
    return rows


def cam_zone_profile(arr: np.ndarray, cam: np.ndarray) -> list:
    """Grad-CAM 중요도가 영역별로 얼마나 분포하는지.

    영역마다 면적이 다르므로 '평균 중요도'로 비교한다 (합계로 보면 넓은 가장자리가 항상 이긴다).
    """
    mask, rn = radial_norm(arr)
    rows = []
    for name, lo, hi in ZONE_BOUNDS:
        m = mask & (rn >= lo) & (rn < hi)
        px = int(m.sum())
        rows.append({
            "영역": name,
            "평균 중요도": float(cam[m].mean()) if px else 0.0,
            "주목 die 수": int(((cam >= 0.5) & m).sum()),
            "영역 die 수": px,
        })
    return rows


def cam_evidence(arr: np.ndarray, cam: np.ndarray, level: float = 0.5) -> dict:
    """모델이 주목한 영역이 실제 불량 die와 얼마나 겹치는지 정량화한다."""
    inside = arr > 0
    total = int(inside.sum())
    defect = int((arr == 2).sum())
    hot = (cam >= level) & inside
    n_hot = int(hot.sum())
    base_rate = defect / total * 100 if total else 0.0
    hot_rate = float((arr[hot] == 2).mean() * 100) if n_hot else 0.0
    # 불량 die 중 몇 %가 주목 영역 안에 들어왔는가
    covered = float((cam[arr == 2] >= level).mean() * 100) if defect else 0.0
    prof = cam_zone_profile(arr, cam)
    hot_zone = max(prof, key=lambda z: z["평균 중요도"])["영역"] if n_hot and prof else None
    return {
        "hot_px": n_hot,
        "defect_count": defect,
        "level": level,
        "hot_share": n_hot / total * 100 if total else 0.0,
        "hot_defect_rate": hot_rate,
        "base_defect_rate": base_rate,
        "lift": (hot_rate / base_rate) if base_rate > 0 else 0.0,
        "coverage": covered,
        "zone_profile": prof,
        "hot_zone": hot_zone,
    }


# ------------------------------------------------------------------
# 드로잉 결과(문자열) → 배열
# ------------------------------------------------------------------
def grid_string_to_array(s: str, n: int = IMG_SIZE) -> np.ndarray:
    """컴포넌트가 보낸 '0121...' 문자열을 (n, n) uint8 배열로."""
    if len(s) != n*n or any(c not in "012" for c in s):
        raise ValueError("잘못된 웨이퍼 그리기 데이터입니다.")
    a = np.frombuffer(s.encode("ascii"), dtype=np.uint8) - ord("0")
    return a.reshape(n, n).astype(np.uint8)
