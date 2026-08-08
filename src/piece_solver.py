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

    # This checks that the piece is in a black spot on the grid.
    def is_on_black_square(self):
        return (self.row + self.col) & 1 == 1


# Piece Events
# ------------------------------------------------------------------------ #


# A piece that was moved from one location to another.
@dataclass(frozen=True)
class PieceMovement:
    before: GridPoint
    after: GridPoint


# A piece that was removed from the board.
@dataclass(frozen=True)
class PieceRemoval:
    point: GridPoint


# A piece that was inserted in the board.
@dataclass(frozen=True)
class PieceAppearance:
    point: GridPoint


@dataclass
class BoardDiff:
    appearances: list[PieceAppearance]
    removals: list[PieceRemoval]
    movements: list[PieceMovement]

    def is_only_appearances(self):
        return len(self.appearances) > 0 and len(self.removals) == 0 and len(self.movements) == 0

    def are_appearances_on_black_squares(self):
        for appearance in self.appearances:
            if not appearance.point.is_on_black_square():
                return False
        return True

    def are_movements_on_black_squares(self):
        for movement in self.movements:
            if not movement.after.is_on_black_square():
                return False
        return True

# Piece data structure
# ------------------------------------------------------------------------ #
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


def direction_from_piece_kind(kind: np.uint8):
    match kind:
        case BoardPiece.Kind.RED:
            return BoardPiece.Direction.UP
        case BoardPiece.Kind.BLUE:
            return BoardPiece.Direction.DOWN
        case _:
            return BoardPiece.Direction.INVALID


def promotion_row_of(direction: int) -> int:
    match direction:
        case BoardPiece.Direction.UP:
            return 0 # top row
        case BoardPiece.Direction.DOWN:
            return BOARD_CELLS_PER_AXIS - 1 # bottom row
        case _:
            return -1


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


# Board data structure
# ------------------------------------------------------------------------ #
class Board:
    def __init__(self):
        self.pieces = np.zeros((BOARD_CELLS_PER_AXIS, BOARD_CELLS_PER_AXIS), np.uint8)
        self.queens: set[GridPoint] = set()

    def at(self, row: int, col: int):
        kind = self.pieces[row, col] 
        if kind == BoardPiece.Kind.EMPTY:
            return None
        return BoardPiece(kind, GridPoint(row, col) in self.queens)

    def copy(self):
        board = Board()
        board.pieces = self.pieces.copy()
        board.queens = self.queens.copy()
        return board


def board_diff(curr_board: Board, last_board: Board) -> BoardDiff:
    diff = BoardDiff([], [], [])

    for kind in (BoardPiece.Kind.RED, BoardPiece.Kind.BLUE):
        last_positions = {GridPoint(row, col) for row, col in np.argwhere(last_board.pieces == kind)}
        curr_positions = {GridPoint(row, col) for row, col in np.argwhere(curr_board.pieces == kind)}

        removed = last_positions - curr_positions
        added = curr_positions - last_positions

        if len(removed) == 1 and len(added) == 1:
            before = next(iter(removed))
            after = next(iter(added))
            diff.movements.append(PieceMovement(before, after))
        else:
            for point in removed:
                diff.removals.append(PieceRemoval(point))
            for point in added:
                diff.appearances.append(PieceAppearance(point))

    return diff


def is_turn_valid(diff: BoardDiff, curr_board: Board, last_board: Board) -> bool:
    # This should happen when the game starts, so it must be valid.
    if diff.is_only_appearances():
        return diff.are_appearances_on_black_squares()

    # After the game has started any piece just randomly appearing is invalid.
    if len(diff.appearances) > 0:
        return False

    # Multiple kills happen in sequence in separate turns.
    # Capturing more than one enemy piece in a single turn is invalid.
    if len(diff.removals) > 1:
        return False

    # Pieces can't be moved to white squares.
    if not diff.are_movements_on_black_squares():
        return False

    # TODO: Implement all of the missing cases.
    return True


# Piece solver helper class
# ------------------------------------------------------------------------ #
class PieceSolver:
    curr_turn = Board()
    last_turn = Board()

    def get_current_board(self):
        return self.curr_turn

    def update(self, square_solver: SquareSolver):
        results = square_solver.get_results()
        if results is None:
            return
        board_img, rect_matrix, _ = results
        self._process(board_img, rect_matrix)

    def diff(self):
        return board_diff(self.curr_turn, self.last_turn)

    def _process(self, board_img, rect_matrix):
        self.curr_turn.queens.clear()

        for row, col in np.ndindex((BOARD_CELLS_PER_AXIS, BOARD_CELLS_PER_AXIS)):
            color = get_color(row, col, board_img, rect_matrix)
            kind = board_piece_kind_from_color(color)
            self.curr_turn.pieces[row, col] = kind
            direction = direction_from_piece_kind(kind)
            if row == promotion_row_of(direction):
                self.curr_turn.queens.add(GridPoint(row, col))

        # Making sure to only calculate this once (it might be expensive).
        diff: BoardDiff|None = None

        if len(self.last_turn.queens) > 0:
            for point in self.last_turn.queens:
                kind = self.curr_turn.pieces[point.row, point.col]
                if kind != BoardPiece.Kind.EMPTY and kind == self.last_turn.pieces[point.row, point.col]:
                    self.curr_turn.queens.add(point)
            diff = self.diff()
            for movement in diff.movements:
                if movement.before in self.last_turn.queens:
                    self.curr_turn.queens.add(movement.after)

        if np.any(self.curr_turn.pieces != self.last_turn.pieces):
            if diff is None:
                diff = self.diff()
            is_valid = is_turn_valid(diff, self.curr_turn, self.last_turn)
            print('valid turn' if is_valid else 'invalid turn')
            self.last_turn.pieces[:] = self.curr_turn.pieces[:]
            self.last_turn.queens.clear()
            self.last_turn.queens.update(self.curr_turn.queens)
    