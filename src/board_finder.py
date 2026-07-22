import time
import threading

import cv2
import cv2.typing as cv2t
import numpy.typing as npt
import numpy as np


def order_points(input_pts: cv2t.MatLike):
    pts = np.asarray(input_pts, dtype=np.float32)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])

    pts = pts[np.argsort(angles)]

    # Find the top-left (smallest x+y)
    start = np.argmin(pts.sum(axis=1))
    pts = np.roll(pts, -start, axis=0)

    # Ensure clockwise ordering
    if np.cross(pts[1] - pts[0], pts[2] - pts[1]) < 0:
        pts[[1, 3]] = pts[[3, 1]]

    return pts


def get_ordered_points_dsize(ordered_pts: cv2t.MatLike) -> tuple[int, int]:
    tl, tr, br, bl = ordered_pts

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = int(max(width_a, width_b))

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = int(max(height_a, height_b))

    return max_width, max_height


def correct_perspective(img: cv2t.MatLike, pts: cv2t.MatLike, threshold: int = 0) -> cv2t.MatLike:
    assert len(pts) == 4
    src_pts = order_points(pts)
    width, height = get_ordered_points_dsize(src_pts)
    dst_pts = np.float32([
        [threshold, threshold],
        [width - 1 + threshold, threshold],
        [width - 1 + threshold, height - 1 + threshold],
        [threshold, height - 1 + threshold],
    ])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_image = cv2.warpPerspective(img, M, (width + 2 * threshold, height + 2 * threshold))
    return warped_image


PROCESS_INTERVAL_SECONDS = 0.1
OUTPUT_IMG_SCALE = 0.5


class BoardFinder:
    lock: threading.Lock = threading.Lock()
    processing: bool = False
    last_update_time: float = 0
    frame_roi: cv2t.MatLike|None = None

    def update(self, frame: npt.NDArray[np.uint32], spawn_thread=True):
        current_time = time.time()
        if current_time - self.last_update_time >= PROCESS_INTERVAL_SECONDS:
            with self.lock:
                if self.processing:
                    return
                self.processing = True
            if spawn_thread:
                thread = threading.Thread(target=self._process, args=(frame,), daemon=True)
                thread.start()
            else:
                self._process(frame)
            self.last_update_time = current_time
    
    def get_frame_roi(self) -> cv2t.MatLike|None:
        with self.lock:
            return self.frame_roi

    def _process(self, frame: npt.NDArray[np.uint32]):
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_blurred = cv2.GaussianBlur(frame_gray, (5, 5), 0)
        _, frame_otsu = cv2.threshold(frame_blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        max_region: tuple[float, cv2t.MatLike|None] = (0, None)
        contours, _ = cv2.findContours(frame_otsu, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if 4000 < area:
                epsilon = 0.02 * cv2.arcLength(contour, True)
                poly = cv2.approxPolyDP(contour, epsilon, True)
                if len(poly) == 4:
                    pts = poly.reshape(4, 2)
                    if area > max_region[0]:
                        max_region = (area, pts)

        _, pts = max_region
        if pts is not None:
            output_img = correct_perspective(frame, pts)
            output_img = cv2.resize(output_img, None, fx=OUTPUT_IMG_SCALE, fy=OUTPUT_IMG_SCALE)
        else:
            output_img = None
        
        with self.lock:
            self.frame_roi = output_img
            self.processing = False
