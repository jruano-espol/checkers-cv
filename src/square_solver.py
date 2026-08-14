import threading
import time

import cv2
import cv2.typing as cv2t
import numpy as np
import numpy.typing as npt

from board_finder import BoardFinder


def get_rect_center(rect: cv2t.Rect) -> tuple[int, int]:
    x, y, w, h = rect
    center_x = (x + (x + w)) / 2.0
    center_y = (y + (y + h)) / 2.0
    return int(center_x), int(center_y)


def get_cropped_without_border(img: cv2t.MatLike, border_size_x: float, border_size_y: float) -> cv2t.MatLike:
    assert 0.0 <= border_size_x < 0.5
    assert 0.0 <= border_size_y < 0.5
    h, w = img.shape[:2]
    bx = int(border_size_x * w)
    by = int(border_size_y * h)
    return img[by:h-by*2, bx:w-bx*2]


def get_debug_image(board_img: cv2t.MatLike, rect_matrix: npt.NDArray[np.int32], square_rects: list[cv2t.Rect]) -> cv2t.MatLike:
    img_debug = board_img.copy()
    for rect in rect_matrix.reshape(-1, 4):
        x, y, w, h = rect
        center = get_rect_center(rect)
        cv2.rectangle(img_debug, (int(x), int(y)), (int(x) + int(w), int(y) + int(h)), (255, 0, 0), 1)
    rect_number = 0
    for rect in square_rects:
            x, y, w, h = rect
            center = get_rect_center(rect)
            cv2.putText(img_debug, str(rect_number), center, cv2.FONT_HERSHEY_DUPLEX, fontScale=0.25, color=(125, 246, 55), thickness=1)
            cv2.rectangle(img_debug, (int(x), int(y)), (int(x) + int(w), int(y) + int(h)), (0, 255, 0), 2)
            rect_number += 1
    return img_debug


PROCESS_INTERVAL_SECONDS = 0.001
BOARD_CELLS_PER_AXIS = 8
BOARD_SIZE = BOARD_CELLS_PER_AXIS ** 2


class SquareSolver:
    lock: threading.Lock = threading.Lock()
    processing: bool = False
    last_update_time: float = .0
    board_img: cv2t.MatLike|None = None
    rect_matrix: npt.NDArray[np.int32]|None = None
    square_rects: list[cv2t.Rect]|None = None

    def update(self, board_finder: BoardFinder, is_hand_on_screen: bool, spawn_thread=True):
        current_time = time.time()
        if current_time - self.last_update_time >= PROCESS_INTERVAL_SECONDS:
            frame_roi = board_finder.get_frame_roi()
            if frame_roi is None:
                return
            with self.lock:
                if self.processing:
                    return
                self.processing = True
            if spawn_thread:
                thread = threading.Thread(target=self._process, args=(frame_roi, is_hand_on_screen), daemon=True)
                thread.start()
            else:
                self._process(frame_roi, is_hand_on_screen)
            self.last_update_time = current_time
    
    def _failed_processing(self) -> None:
        with self.lock:
            self.processing = False
            self.board_img = None
            self.rect_matrix = None
            self.square_rects = None

    def _process(self, board_img: npt.NDArray[np.uint32], is_hand_on_screen: bool):
        if is_hand_on_screen:
            return self._failed_processing()

        board_img = get_cropped_without_border(board_img, 0.02, 0.02)
        height, width = board_img.shape[:2]
        img_area = width * height

        if img_area == 0:
            return self._failed_processing()

        img_gray = cv2.cvtColor(board_img, cv2.COLOR_BGR2GRAY)
        img_blurred = cv2.GaussianBlur(img_gray, (5, 5), 0)
        _, img_otsu = cv2.threshold(img_blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        img_canny = cv2.Canny(img_otsu, 20, 255)
        img_dilation = cv2.dilate(img_canny, kernel=np.ones((3, 3), np.uint8), iterations=1) 
        min_line_length = min(width, height) * 0.8
        lines = cv2.HoughLinesP(img_dilation, 1, np.pi/180, threshold=50, minLineLength=min_line_length, maxLineGap=10)
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line
                cv2.line(img_dilation, (x1, y1), (x2, y2), (255, 255, 255), 2)
        img_dilation_2 = cv2.dilate(img_dilation, kernel=np.ones((3, 3), np.uint8), iterations=3) 
        cv2.rectangle(img_dilation_2, (0, 0), (width, height), (255, 255, 255), 15)
        img_erosion = cv2.erode(img_dilation_2, kernel=np.ones((3, 3), np.uint8), iterations=2)

        square_rects: list[cv2t.Rect] = []
        ideal_square_area = img_area / BOARD_SIZE
        contours, _ = cv2.findContours(img_erosion, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if 0.7 < area / ideal_square_area < 1.2:
                rect = cv2.boundingRect(contour)
                square_rects.append(rect)

        if len(square_rects) < BOARD_CELLS_PER_AXIS * 4:
            return self._failed_processing()

        rect_matrix = np.empty((BOARD_CELLS_PER_AXIS, BOARD_CELLS_PER_AXIS, 4), dtype=np.int32)
        w, h = width / BOARD_CELLS_PER_AXIS, height / BOARD_CELLS_PER_AXIS
        rects_offset = (width * 0.01, height * 0.01)
        for y in range(0, BOARD_CELLS_PER_AXIS):
            for x in range(0, BOARD_CELLS_PER_AXIS):
                rect_matrix[y, x] = (x * w + rects_offset[0], y * h + rects_offset[1], w, h)

        with self.lock:
            self.processing = False
            self.board_img = board_img
            self.rect_matrix = rect_matrix
            self.square_rects = square_rects
    
    def get_results(self):
        with self.lock:
            if self.board_img is None or self.rect_matrix is None:
                return None
            return (self.board_img, self.rect_matrix, self.square_rects)
    
    def show_debug_image(self):
        results = self.get_results()
        if results is not None:
            board_img, rect_matrix, square_rects = results
            img_debug = get_debug_image(board_img, rect_matrix, square_rects)
            cv2.imshow('squares', img_debug)