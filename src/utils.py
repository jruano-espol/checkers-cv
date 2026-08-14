import ctypes
import math
import threading
import time

import cv2
import cv2.typing as cv2t
import sdl3

from config import *
from piece_solver import PieceSolver, PlayerTurn, GameState, PieceMovement, GridPoint, BoardPiece, Board, color_from_board_piece_kind, board_piece_kind_from_turn


DEBUG_FONT_W, DEBUG_FONT_H = 8, 8
BLACK = sdl3.SDL_FColor(0, 0, 0, 1)
WHITE = sdl3.SDL_FColor(1, 1, 1, 1)
DARK_GRAY = sdl3.SDL_FColor(0.2, 0.2, 0.2, 0.8)


def set_render_draw_color_f32(renderer: sdl3.SDL_Renderer, color: sdl3.SDL_FColor):
    sdl3.SDL_SetRenderDrawColorFloat(renderer, color.r, color.g, color.b, color.a)
    

def draw_text(renderer: sdl3.SDL_Renderer, x: float, y: float, text: str|bytes, **kwargs):
    assert {"scale", "fg_color", "bg_color"} <= kwargs.keys()
    scale = kwargs["scale"]; assert type(scale) in [int, float]
    fg_color = kwargs["fg_color"]; assert type(fg_color) == sdl3.SDL_FColor
    bg_color = kwargs["bg_color"]; assert type(bg_color) == sdl3.SDL_FColor
    center_horizontal = kwargs["center_horizontal"] if "center_horizontal" in kwargs else False; assert type(center_horizontal) == bool
    center_vertical = kwargs["center_vertical"] if "center_vertical" in kwargs else False; assert type(center_vertical) == bool

    box_rect = sdl3.SDL_FRect(
        x * DEBUG_FONT_W * scale,
        y * DEBUG_FONT_H * scale,
        len(text) * DEBUG_FONT_W * scale,
        1 * DEBUG_FONT_H * scale)
    if center_horizontal:
        box_rect.x = (LOGICAL_WINDOW_W/2 - box_rect.w)/2
    if center_vertical:
        box_rect.y = (LOGICAL_WINDOW_H   - box_rect.h)/2
    set_render_draw_color_f32(renderer, bg_color)
    sdl3.SDL_RenderFillRect(renderer, box_rect)
    
    if type(text) == str:
        text = text.encode()
    sdl3.SDL_SetRenderScale(renderer, scale, scale)
    set_render_draw_color_f32(renderer, fg_color)
    sdl3.SDL_RenderDebugText(renderer, box_rect.x / scale, box_rect.y / scale, text)
    sdl3.SDL_SetRenderScale(renderer, 1.0, 1.0)


def calculate_circle_vertices(side_count: int):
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
        vertices[i + 1] = make_vertex(math.cos(theta), math.sin(theta))
    return vertices


def calculate_circle_indices(side_count: int):
    assert side_count >= 3
    indices = (ctypes.c_int * (side_count * 3))()
    for i in range(side_count):
        indices[(i * 3) + 0] = 0 # center
        indices[(i * 3) + 1] = (i + 1) # current edge vertex
        indices[(i * 3) + 2] = (i + 1) % side_count + 1 # next edge vertex (wraps around)
    return indices


BOARD_PIECE_SIDE_COUNT = 20
BOARD_PIECE_VERTICES = calculate_circle_vertices(side_count=BOARD_PIECE_SIDE_COUNT)
BOARD_PIECE_INDICES = calculate_circle_indices(side_count=BOARD_PIECE_SIDE_COUNT)


def draw_crown(renderer: sdl3.SDL_Renderer, x: float, y: float, size: float, color: sdl3.SDL_FColor):
    def make_vertex(x: float, y: float, color: sdl3.SDL_FColor):
        return sdl3.SDL_Vertex(
            position = sdl3.SDL_FPoint(x, y),
            color = color,
            tex_coord = sdl3.SDL_FPoint(0.0, 0.0),
        )
    vertices = (sdl3.SDL_Vertex * 9)(
        # left tri
        make_vertex(x,              y + size * 0.5, color),
        make_vertex(x - size * 0.5, y + size * 0.5, color),
        make_vertex(x - size * 0.5, y - size * 0.5, color),
        # right tri
        make_vertex(x,              y + size * 0.5, color),
        make_vertex(x + size * 0.5, y - size * 0.5, color),
        make_vertex(x + size * 0.5, y + size * 0.5, color),
        # center tri
        make_vertex(x,              y - size * 0.5, color),
        make_vertex(x - size * 0.5, y + size * 0.5, color),
        make_vertex(x + size * 0.5, y + size * 0.5, color),
    )
    set_render_draw_color_f32(renderer, color)
    sdl3.SDL_RenderGeometry(renderer, None, vertices, len(vertices), None, 0)


def draw_board_piece(renderer: sdl3.SDL_Renderer, center_x: float, center_y: float, radius: float, color: sdl3.SDL_FColor):
    vertices = (sdl3.SDL_Vertex * len(BOARD_PIECE_VERTICES))(*BOARD_PIECE_VERTICES)
    for vertex in vertices:
        vertex.position.x = center_x + radius * vertex.position.x
        vertex.position.y = center_y + radius * vertex.position.y
        vertex.color = color
    set_render_draw_color_f32(renderer, color)
    sdl3.SDL_RenderGeometry(renderer, None, vertices, len(vertices), BOARD_PIECE_INDICES, len(BOARD_PIECE_INDICES))


def split_sentence(text: bytes|str, words_per_sentence: int) -> list[bytes]:
    if type(text) == str:
        text = text.encode()
    words = text.split(b' ')
    sentences = []
    current = []
    for i, word in enumerate(words):
        if i != 0 and i % words_per_sentence == 0:
            sentences.append(b' '.join(current))
            current.clear()
        current.append(word)
    if len(current) > 0:
        sentences.append(b' '.join(current))
    return sentences


def draw_LHS_ui(renderer: sdl3.SDL_Renderer, piece_solver: PieceSolver):
    match piece_solver.game_state:
        case GameState.IN_PROGRESS:
            turn = piece_solver.player_turn
            color = color_from_board_piece_kind(board_piece_kind_from_turn(turn))
            draw_text(renderer, 0, 1, f"Turn: {PlayerTurn.name(turn)}",
                      scale=3, fg_color=color, bg_color=DARK_GRAY, center_horizontal=True)
        case GameState.INVALID_TURN:
            red = color_from_board_piece_kind(BoardPiece.Kind.RED)
            color = WHITE; row = 2; scale  = 3
            draw_text(renderer, 0, row, b"Invalid turn:", scale=scale, fg_color=red, bg_color=DARK_GRAY, center_horizontal=True); row += 1
            for text in split_sentence(piece_solver.invalid_reason, 4):
                draw_text(renderer, 0, row, text, scale=scale, fg_color=color, bg_color=DARK_GRAY, center_horizontal=True); row += 1
            row += 2
            for text in split_sentence(b"Go back to the previous valid state of the board", 4):
                draw_text(renderer, 0, row, text, scale=scale, fg_color=color, bg_color=DARK_GRAY, center_horizontal=True); row += 1
        case GameState.RED_WON:
            color = color_from_board_piece_kind(BoardPiece.Kind.RED)
            draw_text(renderer, 0, 0, b"The Red player won!",
                      scale=3, fg_color=color, bg_color=DARK_GRAY, center_horizontal=True, center_vertical=True)
        case GameState.BLUE_WON:
            color = color_from_board_piece_kind(BoardPiece.Kind.BLUE)
            draw_text(renderer, 0, 0, b"The Blue player won!",
                      scale=3, fg_color=color, bg_color=DARK_GRAY, center_horizontal=True, center_vertical=True)


def draw_RHS_ui(renderer: sdl3.SDL_Renderer, piece_solver: PieceSolver):
    if piece_solver.game_state == GameState.INVALID_TURN:
        draw_board(renderer, piece_solver.last_turn, [])
    else:
        draw_board(renderer, piece_solver.curr_turn, piece_solver.available_captures)


def draw_board(renderer: sdl3.SDL_Renderer, board: Board, available_captures: list[PieceMovement]):
    board_size = BOARD_CELLS_PER_AXIS * CELL_SIZE
    start_x_offset = LOGICAL_WINDOW_W/2 + (LOGICAL_WINDOW_W/2 - board_size)/2
    start_y_offset = 0

    for row in range(0, BOARD_CELLS_PER_AXIS):
        for col in range(0, BOARD_CELLS_PER_AXIS):
            point = GridPoint(row, col)
            square_color = WHITE if ((row + col) & 1 == 0) else BLACK
            cell_rect = sdl3.SDL_FRect(
                start_x_offset + col * CELL_SIZE,
                start_y_offset + row * CELL_SIZE,
                CELL_SIZE,
                CELL_SIZE)

            set_render_draw_color_f32(renderer, square_color)
            sdl3.SDL_RenderFillRect(renderer, cell_rect)

            capture_alpha = int(0.3 * 255)
            if any(move.before == point for move in available_captures):
                sdl3.SDL_SetRenderDrawColor(renderer, 140, 252, 136, capture_alpha)
                sdl3.SDL_RenderFillRect(renderer, cell_rect)
            elif any(move.after == point for move in available_captures):
                sdl3.SDL_SetRenderDrawColor(renderer, 114, 244, 244, capture_alpha)
                sdl3.SDL_RenderFillRect(renderer, cell_rect)

            kind = board.pieces[row, col]
            color = color_from_board_piece_kind(kind)
            center_x = cell_rect.x + CELL_SIZE / 2
            center_y = cell_rect.y + CELL_SIZE / 2
            if kind != BoardPiece.Kind.EMPTY:
                draw_board_piece(renderer, center_x, center_y, radius=CELL_SIZE * 0.4, color=color)
            if point in board.queens:
                crown_color = sdl3.SDL_FColor(color.r * 0.4, color.g * 0.4, color.b * 0.4, 1.0)
                draw_crown(renderer, center_x, center_y, size=CELL_SIZE * 0.4, color=crown_color)

    board_rect = sdl3.SDL_FRect(start_x_offset, start_y_offset, board_size, board_size)
    sdl3.SDL_SetRenderDrawColorFloat(renderer, 0.2, 0.2, 0.2, 1.0)
    sdl3.SDL_RenderRect(renderer, board_rect)


CONNECTION_INTERVAL_SECONDS = 2.0


class AsyncVideoCaptureConnector:
    lock: threading.Lock = threading.Lock()
    connecting: bool = False
    capture: cv2.VideoCapture|None = None
    first_frame: cv2t.MatLike|None = None
    failed: bool = False
    last_connection_attempt: float = 0.0

    def start_connect(self, url: str):
        current_time = time.time()
        timed_out = (current_time - self.last_connection_attempt >= CONNECTION_INTERVAL_SECONDS)
        if timed_out:
            with self.lock:
                if self.connecting:
                    return
                self.connecting = True
                self.capture = None
                self.first_frame = None
                self.failed = False
            thread = threading.Thread(target=self._connect_worker, args=(url,), daemon=True)
            thread.start()
            self.last_connection_attempt = current_time

    def _connect_worker(self, url: str):
        capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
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
    # NOTE: The format here is VERY important. Don't change it. It must match OpenCV's format, which is BGR 24-bit.
    return sdl3.SDL_CreateTexture(renderer, sdl3.SDL_PIXELFORMAT_BGR24, sdl3.SDL_TEXTUREACCESS_STREAMING, width, height)


def update_texture_with_image(texture: sdl3.LP_SDL_Texture, image: cv2t.MatLike):
    _, width = image.shape[:2]
    channels = image.shape[-1] if image.ndim == 3 else 1
    sdl3.SDL_UpdateTexture(texture, None, image.ctypes.data, width * channels)


def texture_from_image(renderer: sdl3.SDL_Renderer, image: cv2t.MatLike):
    height, width = image.shape[:2]
    tex = create_video_texture(renderer, width, height)
    update_texture_with_image(tex, image)
    return tex