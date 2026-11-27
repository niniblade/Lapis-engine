"""Single source of truth: board <-> tensor, move <-> class index.

v2: CANONICAL ORIENTATION. The position is always encoded from the point of view
of the side to move: "own" pieces are planes 0-5, "opponent" pieces are planes 6-11,
and when Black is to move the board is flipped vertically. Moves are flipped the
same way, so the network only ever has to learn ONE side of chess (2x effective data).
"""
import chess
import numpy as np

# 0-5 own P,N,B,R,Q,K | 6-11 opponent P,N,B,R,Q,K
# 12 own O-O | 13 own O-O-O | 14 opp O-O | 15 opp O-O-O
# 16 en-passant target square | 17 halfmove clock (stored raw, /100 in dataset)
PLANES = 18


def _underpromos():
    """Under-promotions in canonical orientation (mover always promotes on rank 8)."""
    entries = []
    for f in range(8):
        for df in (-1, 0, 1):
            tf = f + df
            if 0 <= tf < 8:
                for piece in (chess.KNIGHT, chess.BISHOP, chess.ROOK):
                    entries.append((chess.square(f, 6), chess.square(tf, 7), piece))
    return entries


UNDERPROMOS = _underpromos()                      # 66 entries
UP_INDEX = {e: 4096 + i for i, e in enumerate(UNDERPROMOS)}
NUM_MOVES = 4096 + len(UNDERPROMOS)               # 4162


def _o(sq: int, turn: bool) -> int:
    """Map a real square to canonical orientation (and back: it is its own inverse)."""
    return sq if turn == chess.WHITE else chess.square_mirror(sq)


def encode_board(board: chess.Board) -> np.ndarray:
    """(18, 8, 8) uint8, from the side-to-move's point of view."""
    x = np.zeros((PLANES, 8, 8), dtype=np.uint8)
    me = board.turn
    for sq, pc in board.piece_map().items():
        s = _o(sq, me)
        plane = (pc.piece_type - 1) + (0 if pc.color == me else 6)
        x[plane, s >> 3, s & 7] = 1
    x[12] = board.has_kingside_castling_rights(me)
    x[13] = board.has_queenside_castling_rights(me)
    x[14] = board.has_kingside_castling_rights(not me)
    x[15] = board.has_queenside_castling_rights(not me)
    if board.ep_square is not None and board.has_legal_en_passant():
        s = _o(board.ep_square, me)
        x[16, s >> 3, s & 7] = 1
    x[17] = min(board.halfmove_clock, 100)
    return x


def encode_input(board: chess.Board) -> np.ndarray:
    """float32 network input (same scaling the Dataset applies)."""
    x = encode_board(board).astype(np.float32)
    x[17] /= 100.0
    return x


def move_to_index(move: chess.Move, turn: bool) -> int:
    """`turn` = side to move in the position the move is played from."""
    f, t = _o(move.from_square, turn), _o(move.to_square, turn)
    if move.promotion and move.promotion != chess.QUEEN:
        return UP_INDEX[(f, t, move.promotion)]
    return f * 64 + t


def index_to_move(idx: int, board: chess.Board) -> chess.Move:
    turn = board.turn
    if idx >= 4096:
        f, t, p = UNDERPROMOS[idx - 4096]
        return chess.Move(_o(f, turn), _o(t, turn), promotion=p)
    f, t = divmod(idx, 64)
    f, t = _o(f, turn), _o(t, turn)
    promo = None
    if board.piece_type_at(f) == chess.PAWN and chess.square_rank(t) in (0, 7):
        promo = chess.QUEEN
    return chess.Move(f, t, promotion=promo)


def legal_mask(board: chess.Board) -> np.ndarray:
    m = np.zeros(NUM_MOVES, dtype=bool)
    for mv in board.legal_moves:
        m[move_to_index(mv, board.turn)] = True
    return m


def pick_move(logits: np.ndarray, board: chess.Board, temperature: float = 0.0):
    """Mask illegal moves, then argmax (t=0) or sample (t>0). Never illegal."""
    logits = np.where(legal_mask(board), logits, -np.inf)
    if temperature <= 0:
        return index_to_move(int(logits.argmax()), board)
    p = np.exp((logits - logits.max()) / temperature)
    p /= p.sum()
    return index_to_move(int(np.random.choice(NUM_MOVES, p=p)), board)
