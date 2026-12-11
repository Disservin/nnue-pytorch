from .pp_3wide import PP3Wide


class KingSafety(PP3Wide):
    """Attack state of each square in the zone of each king.

    The zone of a king is the 3x4 box from one rank behind it to two ranks in front of it
    (forward as seen by its owner), one file to either side, numbered
    slot = (dy + 1) * 3 + (dx + 1) with dx mirrored so that +1 points to the nearer board
    edge side (h-file for a king on files e-h, a-file for files a-d). The state of a square is
    a 6-bit mask: bits 0-4 for an attack by an enemy pawn, knight, bishop, rook or queen, bit 5
    for an attack by a friendly piece other than the king. A nonzero state is active as
    ((king != perspective) * 12 + slot) * 64 + state, so at most 24 features are active.

    Must match Features::KingSafety in Stockfish and KingSafety in the C++ data loader.
    """

    HASH = 0x6B5A4E17
    FEATURE_NAME = "King_Safety"
    INPUT_FEATURE_NAME = "King_Safety"
    MAX_ACTIVE_FEATURES = 24

    NUM_SLOTS = 12
    NUM_STATES = 64
    NUM_INPUTS = 2 * NUM_SLOTS * NUM_STATES
    NUM_REAL_FEATURES = NUM_INPUTS
