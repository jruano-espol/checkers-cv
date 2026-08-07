from dataclasses import dataclass

import sdl3
import cv2
import cv2.typing as cv2t
import numpy.typing as npt
import numpy as np

from config import BOARD_CELLS_PER_AXIS
from square_solver import SquareSolver, get_rect_center


# This type is used as a location in the grid of the board.
# The board's top left is (0, 0), and the bottom right is (BOARD_CELLS_PER_AXIS-1, BOARD_CELLS_PER_AXIS-1)
@dataclass(frozen=True)
class GridPoint:
    row: int
    col: int


class BoardPiece:
    class Kind:
        EMPTY = 0
        RED = 1
        BLUE = 2
    class Direction:
        INVALID = 0
        UP = 1
        DOWN = 2

    def __init__(self, kind: np.uint8, is_queen: bool):
        self.kind = kind
        self.is_queen = is_queen


def direction_from_piece_type(kind: np.uint8):
    match kind:
        case BoardPiece.Kind.RED:
            return BoardPiece.Direction.UP
        case BoardPiece.Kind.BLUE:
            return BoardPiece.Direction.DOWN
        case _:
            return BoardPiece.Direction.INVALID


def board_piece_kind_from_color(bgr: tuple[int, int, int]):
    pixel = np.array([[bgr]], dtype=np.float32) / 255.0
    hue, saturation, value = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0]
    if 0.4 <= saturation <= 1.0 and 0.3 <= value <= 1.0:
        if 0 <= hue <= 30 or 340 <= hue <= 360:
            return BoardPiece.Kind.RED
        if 150 <= hue <= 250:
            return BoardPiece.Kind.BLUE
    return BoardPiece.Kind.EMPTY


def color_from_board_piece_kind(kind: np.uint8) -> sdl3.SDL_FColor:
    match kind:
        case BoardPiece.Kind.RED:
            return sdl3.SDL_FColor(211/255, 64/255, 58/255, 1.0)
        case BoardPiece.Kind.BLUE:
            return sdl3.SDL_FColor(26/255, 106/255, 189/255, 1.0)
        case _:
            return sdl3.SDL_FColor(0.0, 0.0, 0.0, 1.0)


def get_color(row: int, col: int, board_img: cv2t.MatLike, rect_matrix: npt.NDArray[np.int32]) -> tuple[int, int, int]:
    rect = rect_matrix[row, col]
    x, y = get_rect_center(rect)
    return board_img[y, x]


class Board:
    pieces = np.zeros((BOARD_CELLS_PER_AXIS, BOARD_CELLS_PER_AXIS), np.uint8)
    queens: set[GridPoint] = set()

    def at(self, row: int, col: int):
        kind = self.pieces[row, col] 
        if kind == BoardPiece.Kind.EMPTY:
            return None
        return BoardPiece(kind, GridPoint(row, col) in self.queens)


class PieceSolver:
    curr_turn = Board()
    last_turn = Board()

    def update(self, square_solver: SquareSolver):
        results = square_solver.get_results()
        if results is not None:
            board_img, rect_matrix, _ = results
            self.curr_turn.queens.clear()
            for row, col in np.ndindex((BOARD_CELLS_PER_AXIS, BOARD_CELLS_PER_AXIS)):
                color = get_color(row, col, board_img, rect_matrix)
                kind = board_piece_kind_from_color(color)
                self.curr_turn.pieces[row, col] = kind
                direction = direction_from_piece_type(kind)
                if row == 0 and direction == BoardPiece.Direction.UP:
                    self.curr_turn.queens.add(GridPoint(row, col))
                if row == BOARD_CELLS_PER_AXIS - 1 and direction == BoardPiece.Direction.DOWN:
                    self.curr_turn.queens.add(GridPoint(row, col))
            # TODO: Figure out where the new queens are, based on the last turn and update them on the current board.
            if np.any(self.curr_turn.pieces != self.last_turn.pieces):
                self.last_turn.pieces[:] = self.curr_turn.pieces[:]
                self.last_turn.queens.clear()
                self.last_turn.queens.update(self.curr_turn.queens)
    