import sdl3
import cv2
import cv2.typing as cv2t
import numpy.typing as npt
import numpy as np

from square_solver import SquareSolver, get_rect_center


class BoardPiece:
    EMPTY = 0
    RED = 1
    BLUE = 2


def board_piece_from_color(bgr: tuple[int, int, int]):
    pixel = np.array([[bgr]], dtype=np.float32) / 255.0
    hue, saturation, value = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0]
    if 0.4 <= saturation <= 1.0 and 0.3 <= value <= 1.0:
        if 0 <= hue <= 30 or 340 <= hue <= 360:
            return BoardPiece.RED
        if 150 <= hue <= 250:
            return BoardPiece.BLUE
    return BoardPiece.EMPTY


def color_from_board_piece(kind: int) -> sdl3.SDL_FColor:
    match kind:
        case BoardPiece.RED:
            return sdl3.SDL_FColor(1.0, 0.0, 0.0)
        case BoardPiece.BLUE:
            return sdl3.SDL_FColor(0.0, 0.0, 1.0)
        case _:
            return sdl3.SDL_FColor(0.0, 0.0, 0.0)


def get_color(row: int, col: int, board_img: cv2t.MatLike, rect_matrix: npt.NDArray[np.int32]) -> tuple[int, int, int]:
    rect = rect_matrix[row, col]
    x, y = get_rect_center(rect)
    return board_img[y, x]

class PieceSolver:
    board = np.zeros((8, 8), dtype=np.uint8)
    last_turn = np.zeros((8, 8), dtype=np.uint8)

    def update(self, square_solver: SquareSolver):
        results = square_solver.get_results()
        if results is not None:
            board_img, rect_matrix, _ = results
            for row, col in np.ndindex(self.board.shape[:2]):
                color = get_color(row, col, board_img, rect_matrix)
                self.board[row, col] = board_piece_from_color(color)
            if np.any(self.board != self.last_turn):
                self.last_turn[:] = self.board
    