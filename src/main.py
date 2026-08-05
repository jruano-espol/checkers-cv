import ctypes
import math
import threading
import time

import cv2
import cv2.typing as cv2t
import numpy.typing as npt
import sdl3

from board_finder import BoardFinder
from square_solver import SquareSolver
from piece_solver import PieceSolver, BoardPiece, color_from_board_piece


URL = "http://192.168.100.12:8080/video"

WINDOW_TITLE = b"Checkers"
LOGICAL_WINDOW_W = 640*2
LOGICAL_WINDOW_H = 480
BOARD_CELLS_PER_AXIS = 8
CELL_SIZE = min(LOGICAL_WINDOW_W, LOGICAL_WINDOW_H) / BOARD_CELLS_PER_AXIS
RECONNECT_INTERVAL_SECONDS = 2.0


def calculate_circle_vertices(radius: float, side_count: int):
    assert side_count >= 3
    def make_vertex(x: float, y: float):
        return sdl3.SDL_Vertex(
            position = sdl3.SDL_FPoint(x, y),
            color = sdl3.SDL_FColor(0.0, 0.0, 0.0, 0.0),
            tex_coord = sdl3.SDL_FPoint(0.0, 0.0),
        )
    vertices = (sdl3.SDL_Vertex * (side_count + 1))()
    vertices[0] = make_vertex(0, 0)
    for i in range(side_count):
        theta = (2 * math.pi / side_count) * i
        vertices[i + 1] = make_vertex(radius * math.cos(theta), radius * math.sin(theta))
    return vertices


def calculate_circle_indices(side_count: int):
    assert side_count >= 3
    indices = (ctypes.c_int * (side_count * 3))()
    for i in range(side_count):
        indices[(i * 3) + 0] = 0 # center
        indices[(i * 3) + 1] = (i + 1) # current edge vertex
        indices[(i * 3) + 2] = (i + 1) % side_count + 1 # next edge vertex (wraps around)
    return indices


BOARD_PIECE_VERTICES = calculate_circle_vertices(radius=CELL_SIZE * 0.4, side_count=20)
BOARD_PIECE_INDICES = calculate_circle_indices(side_count=20)


def draw_board_piece(renderer: sdl3.SDL_Renderer, center_x: float, center_y: float, color: sdl3.SDL_FColor):
    vertices = (sdl3.SDL_Vertex * len(BOARD_PIECE_VERTICES))(*BOARD_PIECE_VERTICES)
    for vertex in vertices:
        vertex.position.x += center_x
        vertex.position.y += center_y
        vertex.color = color
    sdl3.SDL_SetRenderDrawColorFloat(renderer, color.r, color.g, color.b, color.a)
    sdl3.SDL_RenderGeometry(renderer, None, vertices, len(vertices), BOARD_PIECE_INDICES, len(BOARD_PIECE_INDICES))


def draw_grid(renderer: sdl3.SDL_Renderer, piece_solver: PieceSolver):
    board_size = BOARD_CELLS_PER_AXIS * CELL_SIZE
    start_x_offset = LOGICAL_WINDOW_W/2 + (LOGICAL_WINDOW_W/2 - board_size)/2
    start_y_offset = 0

    for row in range(0, BOARD_CELLS_PER_AXIS):
        for column in range(0, BOARD_CELLS_PER_AXIS):
            square_color = 1.0 if ((row + column) % 2 == 0) else 0.0
            cell_rect = sdl3.SDL_FRect(
                start_x_offset + column * CELL_SIZE,
                start_y_offset + row * CELL_SIZE,
                CELL_SIZE,
                CELL_SIZE)
            sdl3.SDL_SetRenderDrawColorFloat(renderer, square_color, square_color, square_color, 1.0)
            sdl3.SDL_RenderFillRect(renderer, cell_rect)
            board_piece = piece_solver.board[row, column]
            if board_piece != BoardPiece.EMPTY:
                color = color_from_board_piece(board_piece)
                center_x = cell_rect.x + CELL_SIZE / 2
                center_y = cell_rect.y + CELL_SIZE / 2
                draw_board_piece(renderer, center_x, center_y, color)

    board_rect = sdl3.SDL_FRect(start_x_offset, start_y_offset, board_size, board_size)
    sdl3.SDL_SetRenderDrawColorFloat(renderer, 0.2, 0.2, 0.2, 1.0)
    sdl3.SDL_RenderRect(renderer, board_rect)


class AsyncVideoCaptureConnector:
    lock: threading.Lock = threading.Lock()
    connecting: bool = False
    capture: cv2.VideoCapture|None = None
    first_frame: cv2t.MatLike|None = None
    failed: bool = False

    def start_connect(self):
        with self.lock:
            if self.connecting:
                return
            self.connecting = True
            self.capture = None
            self.first_frame = None
            self.failed = False
        thread = threading.Thread(target=self._connect_worker, daemon=True)
        thread.start()

    def _connect_worker(self):
        capture = cv2.VideoCapture(URL, cv2.CAP_FFMPEG)
        if not capture.isOpened():
            capture.release()
            with self.lock:
                self.connecting = False
                self.failed = True
            return
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ret, first_frame = capture.read()
        if not ret:
            capture.release()
            with self.lock:
                self.connecting = False
                self.failed = True
            return
        with self.lock:
            self.capture = capture
            self.first_frame = first_frame
            self.connecting = False
            self.failed = False

    def get_connection_result(self):
        with self.lock:
            if self.capture is None:
                return None
            result = (self.capture, self.first_frame)
            self.capture = None
            self.first_frame = None
            return result


def create_video_texture(renderer: sdl3.SDL_Renderer, width: int, height: int):
    # NOTE: The format here is VERY important. Don't change it. It must match OpenCV's format, which is apparently BGR 24-bit.
    return sdl3.SDL_CreateTexture(renderer, sdl3.SDL_PIXELFORMAT_BGR24, sdl3.SDL_TEXTUREACCESS_STREAMING, width, height)


def get_channel_count(image: cv2t.MatLike):
    return image.shape[-1] if image.ndim == 3 else 1


def update_texture_with_image(texture: sdl3.LP_SDL_Texture, image: cv2t.MatLike):
    _, width = image.shape[:2]
    channels = get_channel_count(image)
    sdl3.SDL_UpdateTexture(texture, None, image.ctypes.data, width * channels)


def texture_from_image(renderer: sdl3.SDL_Renderer, image: cv2t.MatLike):
    height, width = image.shape[:2]
    tex = create_video_texture(renderer, width, height)
    update_texture_with_image(tex, image)
    return tex


def main():
    # SDL3 initialization.
    if not sdl3.SDL_Init(sdl3.SDL_INIT_VIDEO):
        print("ERROR: Failed to initialize SDL3.")
        exit(1)

    window = sdl3.SDL_CreateWindow(WINDOW_TITLE, LOGICAL_WINDOW_W, LOGICAL_WINDOW_H, sdl3.SDL_WINDOW_RESIZABLE)
    renderer = sdl3.SDL_CreateRenderer(window, None)
    sdl3.SDL_SetRenderLogicalPresentation(renderer, LOGICAL_WINDOW_W, LOGICAL_WINDOW_H, sdl3.SDL_LOGICAL_PRESENTATION_LETTERBOX)

    connector = AsyncVideoCaptureConnector()
    last_reconnect_attempt = 0.0
    first_frame_width = 0
    first_frame_height = 0
    video_capture = None
    video_texture = None
    board_finder = BoardFinder()
    square_solver = SquareSolver()
    piece_solver = PieceSolver()

    should_close_app = False
    event = sdl3.SDL_Event()

    while not should_close_app:
        # Polling events from the event queue.
        while sdl3.SDL_PollEvent(ctypes.byref(event)):
            if event.type == sdl3.SDL_EVENT_QUIT:
                should_close_app = True
                break
        if should_close_app:
            break

        if video_capture == None:
            current_time = time.time()
            timed_out = (current_time - last_reconnect_attempt >= RECONNECT_INTERVAL_SECONDS)
            if timed_out and not connector.connecting:
                connector.start_connect()
                last_reconnect_attempt = current_time

        connection_result = connector.get_connection_result()
        if connection_result != None:
            video_capture, first_frame = connection_result
            first_frame_height, first_frame_width = first_frame.shape[:2]
            if video_texture != None:
                sdl3.SDL_DestroyTexture(video_texture)
            video_texture = texture_from_image(renderer, first_frame)

        if video_capture != None:
            ret, frame = video_capture.read()
            if not ret:
                video_capture.release()
                video_capture = None
            else:
                frame_height, frame_width = frame.shape[:2]
                assert(video_texture != None)
                assert(frame_width == first_frame_width)
                assert(frame_height == first_frame_height)
                update_texture_with_image(video_texture, frame)
                board_finder.update(frame)
                square_solver.update(board_finder)
                piece_solver.update(square_solver)

        sdl3.SDL_SetRenderDrawColorFloat(renderer, 0.0, 0.0, 0.0, 1.0)
        sdl3.SDL_RenderClear(renderer)

        if video_texture != None:
            video_destination_rect = sdl3.SDL_FRect(0, 0, LOGICAL_WINDOW_W/2, LOGICAL_WINDOW_H)
            sdl3.SDL_RenderTexture(renderer, video_texture, None, video_destination_rect)

        if video_capture == None:
            scale = 2
            text = b"Trying to connect..." if connector.connecting else b"Disconnected"
            box_rect = sdl3.SDL_FRect(0, 0, len(text) * 8 * scale, 8 * scale)
            box_rect.x = (LOGICAL_WINDOW_W/2 - box_rect.w)/2
            box_rect.y = (LOGICAL_WINDOW_H   - box_rect.h)/2
            sdl3.SDL_SetRenderDrawColorFloat(renderer, 0.2, 0.2, 0.2, 1.0)
            sdl3.SDL_RenderFillRect(renderer, box_rect)

            sdl3.SDL_SetRenderDrawColorFloat(renderer, 1.0, 1.0, 1.0, 1.0)
            sdl3.SDL_SetRenderScale(renderer, scale, scale)
            sdl3.SDL_RenderDebugText(renderer, box_rect.x / scale, box_rect.y / scale, text)
            sdl3.SDL_SetRenderScale(renderer, 1.0, 1.0)

        # The middle line that separates both halves.
        sdl3.SDL_SetRenderDrawColorFloat(renderer, 0.2, 0.2, 0.2, 1.0)
        sdl3.SDL_RenderLine(renderer, LOGICAL_WINDOW_W/2, 0, LOGICAL_WINDOW_W/2, LOGICAL_WINDOW_H)

        draw_grid(renderer, piece_solver)

        # A line rect that makes it easier to see the boundaries of the screen on a resolution different to the original.
        screen_rect = sdl3.SDL_FRect(0, 0, LOGICAL_WINDOW_W, LOGICAL_WINDOW_H)
        sdl3.SDL_SetRenderDrawColorFloat(renderer, 0.2, 0.2, 0.2, 1.0)
        sdl3.SDL_RenderRect(renderer, screen_rect)

        sdl3.SDL_RenderPresent(renderer)

    if video_capture != None:
        video_capture.release()

    if video_texture != None:
        sdl3.SDL_DestroyTexture(video_texture)

    sdl3.SDL_DestroyRenderer(renderer)
    sdl3.SDL_DestroyWindow(window)

    sdl3.SDL_Quit()


if __name__ == "__main__":
    main()
