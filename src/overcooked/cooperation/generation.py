"""Small partitioned kitchen proposals for bounded cooperation studies."""

from __future__ import annotations

from random import Random


# Each sketch specifies the three working areas and initial equipment access.
# Digits identify workstations here. The corresponding player IDs are sampled.
# The opening order matters because all chefs initially face north and the MDP
# resolves same-step counter exchanges in player ID order.
def _sketch(rng: Random) -> tuple[str, ...]:
    """Mix routes for ingredients, dishes and soup. No profile is assumed. @ai-generated"""
    route = rng.choice((0, 0, 1, 2, 3, 4, 4))
    if route == 0:
        # A cook can receive an onion, with a second chef across the pot.
        return ("XXXDX", "O1X2S", "XXXPX", "XXX3X", "XXXXX")
    if route == 1:
        # A single supplier serves two sides of a pot. Vary the distance
        # between the supply counters and the two cooking stations.
        span = rng.choice((2, 2, 3, 4))
        return (
            "XO" + "X" * (span + 1),
            "D1X2" + " " * (span - 2) + "X",
            "X" * (span + 1) + "PX",
            "X3" + " " * span + "S",
            "X" * (span + 3),
        )
    if route == 2:
        # Separate ingredient and dish supplies with service on the cook's side.
        pot, service = rng.sample("PS", 2)
        return ("XXX" + pot + "X", "O1X2" + service, "X XXX", "X X3D", "XXXXX")
    if route == 3:
        # Service is at a supply station and the pot at the next station.
        source, other = rng.sample("OD", 2)
        return ("X" + source + "X" + other + "XXX", "X1X2X3" + other, "XSXPXXX")
    # Two transfer counters between an ingredient and the pot.
    return ("XOXXXDX", "X1X2X3P", "XXXXXSX")


def partitioned_grid(rng: Random, side: int) -> tuple[str, ...]:
    """Vary equipment, floor extent, orientation and player order. @ai-generated"""
    rows = _sketch(rng)
    grid = [["X"] * side for _ in range(side)]
    top, left = (side - len(rows)) // 2, (side - len(rows[0])) // 2
    for i, row in enumerate(rows, top):
        grid[i][left : left + len(row)] = row
    players = rng.sample("123", 3)
    for i in range(side):
        for j in range(side):
            if grid[i][j].isdigit():
                grid[i][j] = players[int(grid[i][j]) - 1]

    def neighbours(i, j):
        """Adjacent cells within the square. @ai-generated"""
        return [
            (r, c)
            for r, c in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
            if 0 <= r < side and 0 <= c < side
        ]

    def access(i, j):
        """Work tiles bordering a counter. @ai-generated"""
        return [p for p in neighbours(i, j) if grid[p[0]][p[1]] in " 123"]

    # A fixture may move around its working tile if no other station can
    # access the new counter. Shared pots retain their original location.
    fixtures = [
        (i, j) for i in range(side) for j in range(side) if grid[i][j] in "ODPS"
    ]
    rng.shuffle(fixtures)
    for i, j in fixtures:
        starts = access(i, j)
        if len(starts) == 1 and rng.random() < 0.7:
            choices = [
                (r, c)
                for r, c in neighbours(*starts[0])
                if grid[r][c] == "X" and access(r, c) == starts
            ]
            if choices:
                r, c = rng.choice(choices)
                grid[i][j], grid[r][c] = "X", grid[i][j]
    # Extend work areas without joining previously separated components.
    for _ in range(rng.choice((0, 1, 1, 2))):
        choices = [
            (i, j)
            for i in range(1, side - 1)
            for j in range(1, side - 1)
            if grid[i][j] == "X" and len(access(i, j)) == 1
        ]
        if choices:
            i, j = rng.choice(choices)
            grid[i][j] = " "
    if rng.getrandbits(1):
        grid.reverse()
    for _ in range(rng.randrange(4)):
        grid = list(zip(*grid[::-1]))
    return tuple("".join(row) for row in grid)
