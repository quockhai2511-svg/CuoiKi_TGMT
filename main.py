import cv2
import json
import time
import datetime
import threading
import argparse
import numpy as np
from pathlib import Path

# ─────────────────────────────────────────────
#  Kiểm tra & import YOLO
# ─────────────────────────────────────────────
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


# ═══════════════════════════════════════════════════════════
#  ⚙️  CẤU HÌNH — chỉnh trực tiếp ở đây
# ═══════════════════════════════════════════════════════════
CONFIG = {
    # ── Camera / Video ──────────────────────────────────────
    "source":         0,            # 0 = webcam, hoặc "video.mp4"
    "capture_width":  1280,        # ← PHẢI giống nhau ở setup & detection
    "capture_height": 720,         #    Đặt 0 để dùng resolution mặc định camera
    "model":          "yolov8n.pt", # yolov8n (nhanh) | yolov8s | yolov8m (chính xác hơn)
    "confidence":     0.45,        # Ngưỡng phát hiện (0.0 → 1.0)

    # ── Cảnh báo ────────────────────────────────────────────
    "alert_cooldown":    15,       # Giây chờ giữa 2 cảnh báo cùng zone
    "intrusion_delay":   5,
    "save_screenshots":  True,     # Lưu ảnh khi có xâm nhập
    "screenshots_dir":   "alerts/screenshots",

    "telegram_enabled":  True,
    "telegram_token":    "8777770818:AAFK7PnskZzU0RoLeqQKeh912I1waSDCETY",        # ← điền token bot
    "telegram_chat_ids": ["7093833040"],        # ← điền chat_id (có thể nhiều)
}
# ════════════════════════════════════════════════════════════

ZONES_FILE = "zones.json"


def load_zones() -> list:
    if Path(ZONES_FILE).exists():
        try:
            return json.loads(Path(ZONES_FILE).read_text(encoding="utf-8"))
        except Exception:
            pass
    return []


def save_zones(zones: list):
    Path(ZONES_FILE).write_text(
        json.dumps(zones, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_config() -> dict:
    cfg = dict(CONFIG)
    cfg["forbidden_zones"] = load_zones()
    cfg["telegram"] = {
        "enabled":   cfg["telegram_enabled"],
        "token":     cfg["telegram_token"],
        "chat_ids":  cfg["telegram_chat_ids"],
    }
    return cfg


# ═══════════════════════════════════════════════════════════
#  ZONE EDITOR  (bước setup)
# ═══════════════════════════════════════════════════════════
class ZoneEditor:
    """Cho phép người dùng vẽ polygon khu vực cấm bằng chuột."""

    ZONE_COLORS = [
        (0, 0, 255), (0, 100, 255), (0, 200, 255),
        (255, 0, 150), (180, 0, 255),
    ]

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.zones: list = cfg.get("forbidden_zones", [])
        self.pts: list = []
        self._mouse_pos = (0, 0)   # tọa độ trong không gian FRAME GỐC
        self._frame_w = 1          # cập nhật mỗi frame
        self._frame_h = 1
        self._win = "[ SETUP ] Ve khu vuc cam  |  Trai: them diem  |  Phai: hoan thanh  |  Z: xoa  |  S: luu & thoat"

    def _win_to_frame(self, wx: int, wy: int):
        """Chuyển tọa độ chuột trên window → tọa độ pixel frame gốc."""
        try:
            # Kích thước thực tế window đang hiển thị
            _, _, ww, wh = cv2.getWindowImageRect(self._win)
            if ww <= 0 or wh <= 0:
                return wx, wy
        except Exception:
            return wx, wy
        fx = int(wx * self._frame_w / ww)
        fy = int(wy * self._frame_h / wh)
        # clamp
        fx = max(0, min(fx, self._frame_w - 1))
        fy = max(0, min(fy, self._frame_h - 1))
        return fx, fy

    def _mouse_cb(self, event, x, y, *_):
        fx, fy = self._win_to_frame(x, y)
        self._mouse_pos = (fx, fy)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.pts.append((fx, fy))
            print(f"    + Điểm ({fx}, {fy})")
        elif event == cv2.EVENT_RBUTTONDOWN and len(self.pts) >= 3:
            color = self.ZONE_COLORS[len(self.zones) % len(self.ZONE_COLORS)]
            self.zones.append({
                "name": f"Zone {len(self.zones) + 1}",
                "points": list(self.pts),
                "color": list(color)
            })
            print(f"  ✔ Đã thêm Zone {len(self.zones)}")
            self.pts.clear()

    def _draw(self, frame: np.ndarray) -> np.ndarray:
        out = frame.copy()
        for z in self.zones:
            pts = np.array(z["points"], np.int32)
            c = tuple(z["color"])
            ov = out.copy()
            cv2.fillPoly(ov, [pts], c)
            cv2.addWeighted(ov, 0.25, out, 0.75, 0, out)
            cv2.polylines(out, [pts], True, c, 2)
            cx, cy = pts.mean(axis=0).astype(int)
            cv2.putText(out, z["name"], (cx - 30, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        if self.pts:
            for p in self.pts:
                cv2.circle(out, p, 5, (0, 255, 255), -1)
            for i in range(len(self.pts) - 1):
                cv2.line(out, self.pts[i], self.pts[i + 1], (0, 255, 255), 2)
            cv2.line(out, self.pts[-1], self._mouse_pos, (0, 255, 255), 1)

        guide = [
            f"Zones: {len(self.zones)}",
            "Trai: them diem",
            "Phai: hoan thanh (>=3 diem)",
            "Z: xoa zone cuoi",
            "C: huy diem dang ve",
            "S: Luu & Bat dau giam sat",
        ]
        cv2.rectangle(out, (0, 0), (270, len(guide) * 22 + 10), (0, 0, 0), -1)
        for i, t in enumerate(guide):
            color = (0, 255, 136) if i == 0 else (180, 200, 200)
            cv2.putText(out, t, (6, 20 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)
        return out

    def run(self, source):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"✖ Không mở được nguồn: {source}")
            return False

        # Set resolution GIỐNG với run_detection để tọa độ zone khớp hoàn toàn
        w_cfg = self.cfg.get("capture_width", 0)
        h_cfg = self.cfg.get("capture_height", 0)
        if w_cfg and h_cfg:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w_cfg)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h_cfg)

        # Đọc 1 frame đầu để biết kích thước gốc
        ret, first = cap.read()
        if not ret:
            print("✖ Không đọc được frame đầu.")
            cap.release()
            return False
        self._frame_h, self._frame_w = first.shape[:2]

        # WINDOW_NORMAL → cho phép resize, tọa độ chuột sẽ được map về frame gốc
        cv2.namedWindow(self._win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self._win, self._mouse_cb)

        # Đặt kích thước window mặc định vừa màn hình (tối đa 1280×720)
        disp_w = min(self._frame_w, 1280)
        disp_h = int(disp_w * self._frame_h / self._frame_w)
        cv2.resizeWindow(self._win, disp_w, disp_h)
        print(f"  ℹ Frame gốc: {self._frame_w}×{self._frame_h}  |  Cửa sổ: {disp_w}×{disp_h}")
        print("    (Có thể kéo góc cửa sổ để phóng to/thu nhỏ tùy ý)")

        print("\n══ ZONE EDITOR ══════════════════════════════════════")
        print("  Chuột trái  → thêm điểm")
        print("  Chuột phải  → hoàn thành vùng (≥ 3 điểm)")
        print("  Z           → xóa zone vừa vẽ")
        print("  C           → hủy polygon đang vẽ")
        print("  S           → lưu & bắt đầu giám sát")
        print("  Q           → thoát không lưu")
        print("═════════════════════════════════════════════════════\n")

        frame = first  # dùng frame đầu đã đọc
        while True:
            ret2, new_frame = cap.read()
            if ret2:
                frame = new_frame
                self._frame_h, self._frame_w = frame.shape[:2]

            cv2.imshow(self._win, self._draw(frame))
            key = cv2.waitKey(30) & 0xFF

            if key == ord('s'):
                save_zones(self.zones)
                print(f"  ✔ Đã lưu {len(self.zones)} zone → {ZONES_FILE}")
                break
            elif key == ord('q'):
                print("  ⚠ Thoát không lưu.")
                cap.release(); cv2.destroyAllWindows()
                return False
            elif key == ord('z') and self.zones:
                removed = self.zones.pop()
                print(f"  ↩ Đã xóa: {removed['name']}")
            elif key == ord('c'):
                self.pts.clear()

        cap.release()
        cv2.destroyAllWindows()
        return True


# ═══════════════════════════════════════════════════════════
#  TELEGRAM SENDER
# ═══════════════════════════════════════════════════════════
class TelegramSender:
    """Gửi tin nhắn và ảnh qua Telegram Bot API."""

    BASE_URL = "https://api.telegram.org/bot{token}/{method}"

    def __init__(self, token: str, chat_ids: list):
        self.token = token
        self.chat_ids = chat_ids

    def _url(self, method: str) -> str:
        return self.BASE_URL.format(token=self.token, method=method)

    def send_photo(self, caption: str, image_bytes: bytes):
        """Gửi ảnh kèm caption đến tất cả chat_ids."""
        import requests

        for chat_id in self.chat_ids:
            try:
                resp = requests.post(
                    self._url("sendPhoto"),
                    data={"chat_id": chat_id, "caption": caption, "parse_mode": "HTML"},
                    files={"photo": ("alert.jpg", image_bytes, "image/jpeg")},
                    timeout=15,
                )
                if resp.ok:
                    print(f"  📨 Telegram OK → chat_id {chat_id}")
                else:
                    print(f"  ✖ Telegram lỗi [{resp.status_code}]: {resp.text[:120]}")
            except Exception as e:
                print(f"  ✖ Telegram exception: {e}")

    def send_text(self, text: str):
        """Gửi tin nhắn văn bản thuần."""
        import requests

        for chat_id in self.chat_ids:
            try:
                requests.post(
                    self._url("sendMessage"),
                    json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
                    timeout=10,
                )
            except Exception as e:
                print(f"  ✖ Telegram text error: {e}")


# ═══════════════════════════════════════════════════════════
#  CẢNH BÁO
# ═══════════════════════════════════════════════════════════
class AlertManager:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._cooldown: dict[str, float] = {}
        Path(cfg["screenshots_dir"]).mkdir(parents=True, exist_ok=True)
        Path("alerts").mkdir(exist_ok=True)

        tg = cfg.get("telegram", {})
        if tg.get("enabled") and tg.get("token") != "YOUR_BOT_TOKEN_HERE":
            self._tg = TelegramSender(tg["token"], tg["chat_ids"])
        else:
            self._tg = None
            if tg.get("enabled"):
                print("  ⚠ Telegram chưa cấu hình (token mặc định). Kiểm tra CONFIG.")

    def trigger(self, zone_name: str, frame: np.ndarray, n_persons: int,
                intruder_detections: list = None):
        """
        intruder_detections: list of {"bbox": (x1,y1,x2,y2), "conf": float}
                             chỉ những người đang xâm nhập zone này
        """
        now = time.time()
        if now - self._cooldown.get(zone_name, 0) < self.cfg["alert_cooldown"]:
            return

        self._cooldown[zone_name] = now
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        print(f"\n  🚨 CẢNH BÁO  [{ts}]  Zone: {zone_name}  |  {n_persons} người")

        self._log(ts, zone_name, n_persons)

        # ── Vẽ bounding box lên ảnh alert ───────────────────
        alert_frame = frame.copy()

        # Vẽ tất cả zones lên ảnh
        # (dùng lại draw_zones nhưng chỉ highlight zone đang bị xâm nhập)
        if intruder_detections:
            for d in intruder_detections:
                x1, y1, x2, y2 = d["bbox"]
                conf = d["conf"]

                # Hộp đỏ dày nổi bật
                cv2.rectangle(alert_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

                # Label nền đỏ
                label = f"XAM NHAP {conf:.0%}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                cv2.rectangle(alert_frame, (x1, y1 - th - 10), (x1 + tw + 8, y1), (0, 0, 220), -1)
                cv2.putText(alert_frame, label, (x1 + 4, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

                # Dấu chữ thập tại chân người
                fx, fy = (x1 + x2) // 2, y2
                cv2.drawMarker(alert_frame, (fx, fy), (0, 0, 255),
                               cv2.MARKER_CROSS, 20, 2)

        # Timestamp góc dưới phải
        h, w = alert_frame.shape[:2]
        cv2.rectangle(alert_frame, (w - 310, h - 30), (w, h), (0, 0, 0), -1)
        cv2.putText(alert_frame, ts, (w - 306, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        # ── Encode ảnh (đã có box) ───────────────────────────
        _, buf = cv2.imencode(".jpg", alert_frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        img_bytes = buf.tobytes()

        if self.cfg["save_screenshots"]:
            fname = (
                f"{self.cfg['screenshots_dir']}/alert_"
                f"{ts.replace(':', '-').replace(' ', '_')}_{zone_name}.jpg"
            )
            Path(fname).write_bytes(img_bytes)
            print(f"  📸 Ảnh: {fname}")

        if self._tg:
            caption = (
                f"🚨 <b>PHÁT HIỆN XÂM NHẬP</b>\n"
                f"📍 Khu vực : <b>{zone_name}</b>\n"
                f"👤 Số người: <b>{n_persons}</b>\n"
                f"🕐 Thời gian: {ts}"
            )
            threading.Thread(
                target=self._tg.send_photo,
                args=(caption, img_bytes),
                daemon=True,
            ).start()

    # ── helpers ──────────────────────────────────────────────
    def _log(self, ts, zone, n):
        log_file = "alerts/log.json"
        logs = []
        if Path(log_file).exists():
            try:
                logs = json.loads(Path(log_file).read_text(encoding="utf-8"))
            except Exception:
                pass
        logs.append({"time": ts, "zone": zone, "persons": n})
        logs = logs[-1000:]
        Path(log_file).write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")


# ═══════════════════════════════════════════════════════════
#  DETECTOR CHÍNH
# ═══════════════════════════════════════════════════════════
def point_in_poly(px, py, poly) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def bbox_intersects_zone(x1, y1, x2, y2, zone_pts) -> bool:
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    mx, my = (x1 + x2) // 2, y2
    check = [
        (mx, my), (cx, cy),
        (x1, y2), (x2, y2),
        (x1, y1), (x2, y1),
        (cx, y2), (cx, y1),
        (x1, cy), (x2, cy),
    ]
    return any(point_in_poly(px, py, zone_pts) for px, py in check)


def draw_zones(frame: np.ndarray, zones: list) -> np.ndarray:
    for z in zones:
        pts = np.array(z["points"], np.int32)
        c = tuple(z.get("color", [0, 0, 255]))
        ov = frame.copy()
        cv2.fillPoly(ov, [pts], c)
        cv2.addWeighted(ov, 0.20, frame, 0.80, 0, frame)
        cv2.polylines(frame, [pts], True, c, 2)
        cx, cy = pts.mean(axis=0).astype(int)
        cv2.putText(frame, z["name"], (cx - 30, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return frame


def draw_hud(frame: np.ndarray, fps: float, total: int, intruders: int, uptime: str):
    h, w = frame.shape[:2]
    ts = datetime.datetime.now().strftime("%H:%M:%S")

    cv2.rectangle(frame, (0, 0), (310, 135), (0, 0, 0), -1)
    cv2.rectangle(frame, (0, 0), (310, 135), (0, 80, 40), 1)

    lines = [
        ("HE THONG AN NINH AI",       (0, 255, 136)),
        (f"FPS      : {fps:5.1f}",    (160, 200, 160)),
        (f"Nguoi    : {total}",        (160, 200, 160)),
        (f"Xam nhap : {intruders}",   (0, 80, 255) if intruders else (0, 200, 100)),
        (f"Thoi gian: {ts}",           (120, 160, 140)),
        (f"Uptime   : {uptime}",       (100, 140, 120)),
    ]
    for i, (txt, col) in enumerate(lines):
        cv2.putText(frame, txt, (8, 22 + i * 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1)

    if intruders:
        bw = 400
        bx = (w - bw) // 2
        by = h - 55
        cv2.rectangle(frame, (bx, by), (bx + bw, by + 38), (0, 0, 180), -1)
        cv2.rectangle(frame, (bx, by), (bx + bw, by + 38), (0, 0, 255), 2)
        cv2.putText(frame, "!!!  PHAT HIEN XAM NHAP  !!!",
                    (bx + 18, by + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    return frame


def run_detection(cfg: dict):
    if not YOLO_AVAILABLE:
        print("✖ Chưa cài ultralytics. Chạy:  pip install ultralytics")
        return

    zones = cfg.get("forbidden_zones", [])
    if not zones:
        print("⚠ Chưa có zone nào. Chạy:  python main.py --setup")

    print(f"\n  🔄 Đang tải model {cfg['model']} ...")
    model = YOLO(cfg["model"])
    print("  ✔ Model sẵn sàng!\n")

    alert_mgr = AlertManager(cfg)
    source = cfg["source"]
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"✖ Không mở được nguồn: {source}")
        return

    cap_w = cfg.get("capture_width", 1280)
    cap_h = cfg.get("capture_height", 720)
    if cap_w and cap_h:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cap_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cap_h)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  📐 Resolution camera: {actual_w}×{actual_h}")

    WIN = "He Thong An Ninh  |  Q: Thoat  |  S: Chup man hinh  |  SPACE: Tam dung"
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)

    fps_buf: list[float] = []
    start_time = time.time()
    paused = False

    print("  ✔ Hệ thống đang chạy...")
    print("  Q = thoát  |  S = chụp màn hình  |  SPACE = tạm dừng\n")

    # Gửi tin nhắn khởi động
    if alert_mgr._tg:
        alert_mgr._tg.send_text("✅ <b>Hệ thống an ninh đã khởi động</b>\nĐang giám sát các khu vực cấm...")

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                if isinstance(source, str):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

        t0 = time.time()

        results = model(frame, classes=[0], conf=cfg["confidence"], verbose=False)

        detections = []
        intruder_zones: dict[str, int] = {}
        # zone_name → list of {"bbox":..., "conf":...} để vẽ box trong ảnh alert
        zone_detections: dict[str, list] = {}

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                in_zones = []

                for z in zones:
                    if bbox_intersects_zone(x1, y1, x2, y2, z["points"]):
                        zn = z["name"]
                        in_zones.append(zn)
                        intruder_zones[zn] = intruder_zones.get(zn, 0) + 1
                        zone_detections.setdefault(zn, []).append(
                            {"bbox": (x1, y1, x2, y2), "conf": conf}
                        )

                detections.append({"bbox": (x1, y1, x2, y2), "conf": conf, "zones": in_zones})

        for zn, cnt in intruder_zones.items():
            alert_mgr.trigger(zn, frame, cnt, intruder_detections=zone_detections.get(zn, []))

        draw_zones(frame, zones)

        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            intrude = bool(d["zones"])
            color = (0, 0, 255) if intrude else (0, 220, 80)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"Person {d['conf']:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, label, (x1 + 3, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            if intrude:
                cv2.putText(frame, "XAM NHAP!", (x1, y2 + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

        fps_buf.append(1.0 / (time.time() - t0 + 1e-9))
        if len(fps_buf) > 30:
            fps_buf.pop(0)
        fps = float(np.mean(fps_buf))

        uptime = str(datetime.timedelta(seconds=int(time.time() - start_time)))
        draw_hud(frame, fps, len(detections), len(intruder_zones), uptime)

        if paused:
            cv2.putText(frame, "[ TAM DUNG ]", (frame.shape[1] // 2 - 80, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)

        cv2.imshow(WIN, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            fname = f"screenshot_{ts}.jpg"
            cv2.imwrite(fname, frame)
            print(f"  📸 Đã lưu: {fname}")
        elif key == ord(' '):
            paused = not paused
            print(f"  {'⏸ Tạm dừng' if paused else '▶ Tiếp tục'}")

    cap.release()
    cv2.destroyAllWindows()

    if alert_mgr._tg:
        alert_mgr._tg.send_text("🔴 <b>Hệ thống an ninh đã dừng.</b>")

    print("\n  🔴 Hệ thống đã dừng.")


# ═══════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Hệ thống phát hiện xâm nhập AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python main.py                    # Chạy giám sát với webcam
  python main.py --setup            # Vẽ khu vực cấm rồi giám sát
  python main.py --source video.mp4 # Dùng file video
  python main.py --conf 0.6         # Tăng ngưỡng phát hiện
        """
    )
    parser.add_argument("--setup",  action="store_true", help="Mở Zone Editor để vẽ khu vực cấm")
    parser.add_argument("--source", default=None, help="Nguồn video: 0=webcam hoặc đường dẫn file")
    parser.add_argument("--conf",   type=float, default=None, help="Ngưỡng confidence (0.0-1.0)")
    parser.add_argument("--model",  default=None, help="Model YOLO: yolov8n/s/m/l/x.pt")
    args = parser.parse_args()

    cfg = load_config()

    if args.source is not None:
        cfg["source"] = int(args.source) if str(args.source).isdigit() else args.source
    if args.conf is not None:
        cfg["confidence"] = args.conf
    if args.model is not None:
        cfg["model"] = args.model

    print("""
╔══════════════════════════════════════════════╗
║      HỆ THỐNG PHÁT HIỆN XÂM NHẬP - AI       ║
╚══════════════════════════════════════════════╝
""")

    if not YOLO_AVAILABLE:
        print("  ✖ Thiếu thư viện! Chạy lệnh sau để cài đặt:")
        print("\n    pip install ultralytics\n")
        return

    if args.setup or not cfg.get("forbidden_zones"):
        if not cfg.get("forbidden_zones"):
            print("  ⚠ Chưa có khu vực cấm nào. Mở Zone Editor...\n")
        editor = ZoneEditor(cfg)
        ok = editor.run(cfg["source"])
        if not ok:
            return
        cfg = load_config()

    run_detection(cfg)


if __name__ == "__main__":
    main()