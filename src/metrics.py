"""Search quality metrics."""
from src.similarity import top_k


def recall_at_k(returned_ids, true_ids):
    """Return the share of the true top k that the system returned.

    Args:
        returned_ids: song ids the system returned.
        true_ids: song ids of the true top k.

    Returns:
        Number from 0 to 1. 1 means every true id was returned.
    """
    return len(set(returned_ids) & set(true_ids)) / len(true_ids)


def true_top_k(vector, songs, k):
    """Return the ids of the k songs closest to vector, by exact search.

    With writes, the right answer changes during a run, so the ground truth
    is computed over the songs the cluster holds at that moment.

    Args:
        vector: the query vector.
        songs: dict of {song_id: vector}: starting songs, plus uploads, minus deletes.
        k: number of songs to return.
    """
    return [song_id for song_id, _ in top_k(vector, songs, k)]
