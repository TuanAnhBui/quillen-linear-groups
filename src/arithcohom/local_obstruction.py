"""2-local torsion obstruction verification for Bruhat-Tits spectral sequences."""
import numpy as np


def check_2local_obstruction(D01_free, D01_tors):
    """Verify injectivity of d_1^{0->1} on the free part (over Q) and torsion part (mod 2).

    Args:
        D01_free: 2D NumPy integer array for the free-part differential `d_1^{0->1}`.
        D01_tors: 2D NumPy integer array for the 2-torsion differential `d_1^{0->1}`.

    Returns:
        Dict with keys `free_rank`, `free_cols`, `free_injective`,
        `tors_mod2_rank`, `tors_cols`, and `tors_injective`.
    """
    rk_free = int(np.linalg.matrix_rank(D01_free))
    D_mod2 = np.array(D01_tors, dtype=int) % 2
    A = D_mod2.copy()
    rk_t = 0
    for c in range(A.shape[1]):
        piv = next((r for r in range(rk_t, A.shape[0]) if A[r, c] == 1), None)
        if piv is None:
            continue
        A[[rk_t, piv]] = A[[piv, rk_t]]
        for r in range(A.shape[0]):
            if r != rk_t and A[r, c] == 1:
                A[r] ^= A[rk_t]
        rk_t += 1
    return {
        "free_rank": rk_free,
        "free_cols": D01_free.shape[1],
        "free_injective": rk_free == D01_free.shape[1],
        "tors_mod2_rank": rk_t,
        "tors_cols": D01_tors.shape[1],
        "tors_injective": rk_t == D01_tors.shape[1],
    }


check_2local_s4_obstruction = check_2local_obstruction
