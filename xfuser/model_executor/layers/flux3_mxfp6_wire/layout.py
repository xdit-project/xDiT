"""A head group's Q, K and V on the SDMA exchange as the MXFP6 buffers AITER's attention reads. No GPU and no torch.

Every rank has `rows` rows and attends over `heads` heads and all `world * rows` rows. Q is token-major. K and V are
records of 128 tokens of one head. Attention does not depend on the order of its keys, so the receiver keeps them in an
order in which every rank fills whole records: first every rank's `rows // 128` records, rank by rank, then the other
rows of all ranks. Those last ones (the tail) travel in bf16 and the receiver converts them; `rows` divisible by 128
has none.

A rank writes its part for peer p into its image at `p * stage_bytes`, and its own part straight into its inbox.
"""

import functools
from typing import Dict, List, Tuple

D = 128
TILE = 128  # tokens of a K or V record
Q_ROW, SCALE_ROW = 96, 4  # bytes of a token and head: codes, exponents
K_REC, V_REC, V_SREC = 17408, 12288, 512  # bytes of a record: K's with its exponents, V's codes, V's exponents
PIECES = ("q", "qs", "k", "ks", "v", "vs", "tail")
# Bytes that the attention may read behind a piece, or that a K record's first exponent takes before it.
PAD = 1024


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


class Layout:
    def __init__(self, rows: int, heads: int, world: int):
        self.rows, self.heads, self.world = rows, heads, world
        self.records, self.tail = divmod(rows, TILE)  # a rank's whole records of a head, and its other rows
        if not self.records:
            raise ValueError(f"{rows} rows per rank fill no record of {TILE}")
        self.sequence = world * rows
        self.all_records = cdiv(self.sequence, TILE)
        r, h = self.records, heads
        self.stage, self.stage_bytes = self._place(
            q=rows * h * Q_ROW,
            qs=rows * h * SCALE_ROW,
            k=h * r * K_REC,
            ks=r * TILE * h * SCALE_ROW,
            v=h * r * V_REC,
            vs=h * r * V_SREC,
            tail=h * 2 * self.tail * D * 2,
        )
        self.inbox, self.inbox_bytes = self._place(
            q=self.sequence * h * Q_ROW,
            qs=cdiv(self.sequence, 256) * 256 * h * SCALE_ROW,  # the attention reads whole tiles of 256 queries
            k=h * self.all_records * K_REC,
            ks=self.sequence * h * SCALE_ROW,
            v=h * self.all_records * V_REC,
            vs=h * self.all_records * V_SREC,
            tail=world * h * 2 * self.tail * D * 2,
        )

    @staticmethod
    def _place(**sizes) -> Tuple[Dict[str, int], int]:
        """{piece: byte offset} and the bytes of all."""
        at, end = {}, 0
        for piece in PIECES:
            at[piece] = end = cdiv(end + PAD, 256) * 256
            end += sizes[piece]
        return at, cdiv(end + PAD, 256) * 256

    @functools.cached_property
    def steps(self) -> Dict[str, Tuple[int, int, int]]:
        """{piece: bytes from one rank's part to the next in the inbox, from one head to the next there, and in the
        image}."""
        r, h = self.records, self.heads
        tail = 2 * self.tail * D * 2
        return {
            "q": (self.rows * h * Q_ROW, Q_ROW, Q_ROW),
            "qs": (self.rows * h * SCALE_ROW, SCALE_ROW, SCALE_ROW),
            "k": (r * K_REC, self.all_records * K_REC, r * K_REC),
            "ks": (r * TILE * h * SCALE_ROW, SCALE_ROW, SCALE_ROW),
            "v": (r * V_REC, self.all_records * V_REC, r * V_REC),
            "vs": (r * V_SREC, self.all_records * V_SREC, r * V_SREC),
            "tail": (h * tail, tail, tail),
        }

    def copies(self, sender: int, receiver: int) -> List[Tuple[int, int, int]]:
        """[(byte in the sender's image, byte in the receiver's inbox, bytes)] of what `sender` sends `receiver`."""
        r, h, found = self.records, self.heads, []
        whole = {"q": self.rows * h * Q_ROW, "qs": self.rows * h * SCALE_ROW, "ks": r * TILE * h * SCALE_ROW}
        whole["tail"] = h * 2 * self.tail * D * 2
        per_head = {"k": r * K_REC, "v": r * V_REC, "vs": r * V_SREC}
        for piece in PIECES:
            by_rank, by_head, by_head_here = self.steps[piece]
            src, dst = receiver * self.stage_bytes + self.stage[piece], self.inbox[piece] + sender * by_rank
            if piece in whole:
                found.append((src, dst, whole[piece]))
                continue
            # The last byte of a K record is the next token's first exponent: a rank fills the byte before its first
            # record and leaves its last one to the next rank.
            before = int(piece == "k" and sender > 0)
            after = int(piece == "k" and sender < self.world - 1)
            for i in range(h):
                found.append(
                    (src + i * by_head_here - before, dst + i * by_head - before, per_head[piece] + before - after)
                )
        return [c for c in found if c[2]]


layout_of = functools.lru_cache(maxsize=None)(Layout)
