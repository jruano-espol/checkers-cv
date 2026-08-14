from dataclasses import dataclass

import sdl3
import cv2
import cv2.typing as cv2t
import numpy.typing as npt
import numpy as np

from config import BOARD_CELLS_PER_AXIS
from square_solver import SquareSolver, get_rect_center


class GameState:
    NOT_STARTED = 0  # The app waits for the user to move the camera to the board, with some pieces.
    IN_PROGRESS = 1  # No one has won yet, and the turn was valid.
    INVALID_TURN = 2 # The app waits for the player to go back to the last valid board.
    RED_WON = 3      # The red player won.
    BLUE_WON = 4     # The blue player won.


class PlayerTurn:
    RED  = 0 # It is the red's player turn to make a move.
    BLUE = 1 # It is the blue's player turn to make a move.
    FIRST = RED # The game gives that player the first turn.

    @staticmethod
    def flip(turn: int):
        return PlayerTurn.RED if turn == PlayerTurn.BLUE else PlayerTurn.BLUE

    @staticmethod
    def name(turn: int):
        return "red" if turn == PlayerTurn.RED else "blue"


# This type is used as a location in the grid of the board.
# The board's top left is (0, 0), and the bottom right is (BOARD_CELLS_PER_AXIS-1, BOARD_CELLS_PER_AXIS-1)
@dataclass(frozen=True)
class GridPoint:
    row: int
    col: int

    # This checks that the piece is in a black spot on the grid.
    def is_on_black_square(self):
        return (self.row + self.col) & 1 == 1

    def in_bounds(self) -> bool:
        return 0 <= self.row < BOARD_CELLS_PER_AXIS and 0 <= self.col < BOARD_CELLS_PER_AXIS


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


def board_piece_kind_from_turn(turn: int) -> np.uint8:
    match turn:
        case PlayerTurn.RED:
            return BoardPiece.Kind.RED
        case PlayerTurn.BLUE:
            return BoardPiece.Kind.BLUE
        case _:
            return BoardPiece.Kind.EMPTY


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
            return sdl3.SDL_FColor(1.0, 0.0, 1.0, 1.0)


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


    def set(self, other: "Board"):
        self.pieces[:] = other.pieces[:]
        self.queens.clear()
        self.queens.update(other.queens)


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


# Checkers logic helpers
# ------------------------------------------------------------------------ #
def _is_ordinary_move(board: Board, before: GridPoint, after: GridPoint) -> bool:
    if not before.in_bounds() or not after.in_bounds():
        return False
    if before == after:
        return False
    if not before.is_on_black_square() or not after.is_on_black_square():
        return False

    row_delta = after.row - before.row
    col_delta = after.col - before.col
    if abs(row_delta) != 1 or abs(col_delta) != 1:
        return False

    piece_kind = board.pieces[before.row, before.col]
    if piece_kind == BoardPiece.Kind.EMPTY:
        return False

    if before in board.queens:
        return True

    match direction_from_piece_kind(piece_kind):
        case BoardPiece.Direction.UP:
            return row_delta < 0
        case BoardPiece.Direction.DOWN:
            return row_delta > 0
        case _:
            return False


def _is_capture_move(board: Board, before: GridPoint, after: GridPoint) -> bool:
    if not before.in_bounds() or not after.in_bounds():
        return False
    if before == after:
        return False
    if not before.is_on_black_square() or not after.is_on_black_square():
        return False

    piece_kind = board.pieces[before.row, before.col]
    if piece_kind == BoardPiece.Kind.EMPTY:
        return False

    row_delta = after.row - before.row
    col_delta = after.col - before.col
    if abs(row_delta) != 2 or abs(col_delta) != 2:
        return False

    if before in board.queens:
        directions = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    else:
        match direction_from_piece_kind(piece_kind):
            case BoardPiece.Direction.UP:
                directions = [(-1, -1), (-1, 1)]
            case BoardPiece.Direction.DOWN:
                directions = [(1, -1), (1, 1)]
            case _:
                return False

    step_row = row_delta // 2
    step_col = col_delta // 2
    if (step_row, step_col) not in directions:
        return False

    middle = GridPoint(before.row + step_row, before.col + step_col)
    if not middle.in_bounds():
        return False

    middle_kind = board.pieces[middle.row, middle.col]
    if middle_kind == BoardPiece.Kind.EMPTY or middle_kind == piece_kind:
        return False

    landing_kind = board.pieces[after.row, after.col]
    return landing_kind == BoardPiece.Kind.EMPTY


def _get_available_captures(board: Board, turn: int) -> list[PieceMovement]:
    kind = board_piece_kind_from_turn(turn)
    captures: list[PieceMovement] = []
    for row, col in np.argwhere(board.pieces == kind):
        start = GridPoint(int(row), int(col))
        if start in board.queens:
            queen_dirs = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
            for row_step, col_step in queen_dirs:
                middle = GridPoint(start.row + row_step, start.col + col_step)
                landing = GridPoint(start.row + 2 * row_step, start.col + 2 * col_step)
                if not middle.in_bounds() or not landing.in_bounds():
                    continue
                middle_kind = board.pieces[middle.row, middle.col]
                if middle_kind == BoardPiece.Kind.EMPTY or middle_kind == kind:
                    continue
                if board.pieces[landing.row, landing.col] == BoardPiece.Kind.EMPTY:
                    captures.append(PieceMovement(start, landing))
                    break
        else:
            match direction_from_piece_kind(kind):
                case BoardPiece.Direction.UP:
                    directions = [(-1, -1), (-1, 1)]
                case BoardPiece.Direction.DOWN:
                    directions = [(1, -1), (1, 1)]
                case _:
                    continue

            for row_step, col_step in directions:
                middle = GridPoint(start.row + row_step, start.col + col_step)
                landing = GridPoint(start.row + 2 * row_step, start.col + 2 * col_step)
                if not middle.in_bounds() or not landing.in_bounds():
                    continue
                middle_kind = board.pieces[middle.row, middle.col]
                if middle_kind == BoardPiece.Kind.EMPTY or middle_kind == kind:
                    continue
                if board.pieces[landing.row, landing.col] == BoardPiece.Kind.EMPTY:
                    captures.append(PieceMovement(start, landing))
                    break
    return captures


def _get_legal_moves(board: Board, turn: int) -> list[PieceMovement]:
    kind = board_piece_kind_from_turn(turn)
    assert kind != BoardPiece.Kind.EMPTY

    captures = _get_available_captures(board, turn)
    if captures:
        return captures

    legal: list[PieceMovement] = []
    for row, col in np.argwhere(board.pieces == kind):
        start = GridPoint(int(row), int(col))

        if start in board.queens:
            directions = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        else:
            match direction_from_piece_kind(kind):
                case BoardPiece.Direction.UP:
                    directions = [(-1, -1), (-1, 1)]
                case BoardPiece.Direction.DOWN:
                    directions = [(1, -1), (1, 1)]
                case _:
                    continue

        for row_step, col_step in directions:
            after = GridPoint(start.row + row_step, start.col + col_step)
            if _is_ordinary_move(board, start, after):
                legal.append(PieceMovement(start, after))

    return legal


# Piece solver helper class
# ------------------------------------------------------------------------ #
class PieceSolver:
    curr_turn = Board()
    last_turn = Board()
    game_state = GameState.NOT_STARTED
    player_turn = PlayerTurn.flip(PlayerTurn.FIRST)
    available_captures: list[GridPoint] = []
    invalid_reason: str = ""


    def update(self, square_solver: SquareSolver):
        results = square_solver.get_results()
        if results is None:
            return
        board_img, rect_matrix, _ = results
        self._process(board_img, rect_matrix)


    def diff(self):
        return board_diff(self.curr_turn, self.last_turn)


    def validate_turn(self, diff: BoardDiff) -> tuple[bool, str]:
        if self.game_state == GameState.BLUE_WON or self.game_state == GameState.RED_WON:
            return True, ""

        # This should happen when the game starts, so it must be valid.
        if diff.is_only_appearances():
            if diff.are_appearances_on_black_squares():
                self.game_state = GameState.IN_PROGRESS
                return True, ""
            else:
                return False, "Starting pieces must be placed on black squares"

        # After the game has started any piece just randomly appearing is invalid.
        if len(diff.appearances) > 0:
            return False, "The game has already started, any pieces appearing is invalid"

        # Multiple kills happen in sequence in separate turns.
        # Capturing more than one enemy piece in a single turn is invalid.
        if len(diff.removals) > 1:
            return False, "A turn can't remove or capture more than one piece"

        if len(diff.movements) != 1:
            return False, "A turn must have exactly one movement"

        movement = diff.movements[0]
        before = movement.before
        after = movement.after

        # A move must start from a real piece and end on a black square.
        if not before.in_bounds() or not after.in_bounds():
            return False, "The move must stay on the board"
        if not before.is_on_black_square() or not after.is_on_black_square():
            return False, "The move must end on a black square"

        before_kind = self.last_turn.pieces[before.row, before.col]
        if before_kind == BoardPiece.Kind.EMPTY:
            return False, "The source square must not be empty"

        # The moving piece must still be the same piece after the move.
        if self.curr_turn.pieces[after.row, after.col] != before_kind:
            return False, "The moved piece must remain the same piece"

        if before_kind != board_piece_kind_from_turn(self.player_turn):
            return False, f"It is the {PlayerTurn.name(self.player_turn)} player's turn"

        # If a capture is available for that player's pieces, this turn must be a capture.
        if len(self.available_captures) > 0:
            if len(diff.removals) != 1 or not _is_capture_move(self.last_turn, before, after):
                return False, "A capture is mandatory when one is available"
            return True, ""

        # No capture available: the move must be a legal non-capture move.
        if len(diff.removals) == 1:
            if _is_capture_move(self.last_turn, before, after):
                return True, ""
            else:
                return False, "A capture is illegal when no capture is available"

        if _is_ordinary_move(self.last_turn, before, after):
            return True, ""
        return False, "The move is not a legal ordinary move"


    def check_winner(self, diff: BoardDiff):
        if self.game_state == GameState.RED_WON or self.game_state == GameState.BLUE_WON:
            return

        red_has_pieces = np.any(self.curr_turn.pieces == BoardPiece.Kind.RED)
        blue_has_pieces = np.any(self.curr_turn.pieces == BoardPiece.Kind.BLUE)

        # A player loses if they have no pieces left.
        if not red_has_pieces and blue_has_pieces:
            self.game_state = GameState.BLUE_WON
            return
        if not blue_has_pieces and red_has_pieces:
            self.game_state = GameState.RED_WON
            return

        red_moves = _get_legal_moves(self.curr_turn, PlayerTurn.RED)
        blue_moves = _get_legal_moves(self.curr_turn, PlayerTurn.BLUE)

        red_has_moves = red_has_pieces and len(red_moves) > 0
        blue_has_moves = blue_has_pieces and len(blue_moves) > 0

        # A player loses if they are left with no legal move.
        if red_has_pieces and not red_has_moves and blue_has_moves:
            self.game_state = GameState.BLUE_WON
            return
        if blue_has_pieces and not blue_has_moves and red_has_moves:
            self.game_state = GameState.RED_WON
            return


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

        self.available_captures = _get_available_captures(self.last_turn, self.player_turn)

        if np.any(self.curr_turn.pieces != self.last_turn.pieces):
            if self.game_state != GameState.INVALID_TURN:
                if diff is None:
                    diff = self.diff()
                valid, reason = self.validate_turn(diff)
                if valid:
                    captures_after = _get_available_captures(self.curr_turn, self.player_turn)
                    chain_captures = len(captures_after) > 0 and len(self.available_captures) > 0
                    if not chain_captures:
                        self.player_turn = PlayerTurn.flip(self.player_turn)
                    self.check_winner(diff)
                    self.last_turn.set(self.curr_turn)
                else:
                    self.game_state = GameState.INVALID_TURN
                self.invalid_reason = reason
        else:
            if self.game_state == GameState.INVALID_TURN:
                self.game_state = GameState.IN_PROGRESS
    