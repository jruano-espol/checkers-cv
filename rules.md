1. Board
    - 8x8 board.
    - Only the 32 dark squares are playable.
    - The game can start in any state.
        - Each player can have any amount of pieces (from 1 to 12).
        - Each piece can be in any valid playable spot.
    - Two colors: red and blue.

2. Normal pieces
    - Move one square diagonally forward.
    - Can't move diagonally backward.
    - Can capture an opponent by jumping diagonally over it into an empty square.

3. Captures are mandatory
    - If you have any available capture, you must make a capture.
    - You cannot choose an ordinary diagonal move instead.

4. Multiple captures
    - If you capture and the same piece can immediately capture another piece, you must continue capturing with that piece.
    - If another capture is available from the new position, the sequence continues.
    - Each one of these captures is processed as a single turn for simplicity.

5. Promotion
    - When a normal piece reaches the opponent's back row, it becomes a queen.
    - A queen can:
        - Move diagonally forward.
        - Move diagonally backward.
        - Capture forward.
        - Capture backward.
    - They can only move one square at a time.

6. Winning condition
    - The game ends when one player captures all opponent pieces, or leaves them with no legal move