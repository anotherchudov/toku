def evaluate(golden_and_retrieved_sources: list[tuple[list[str], list[str]]]):
    """
    Evaluate the quality of retrieved sources.

    Args:
        golden_sources: List of golden sources.
        retrieved_sources: List of retrieved sources.

    Returns:
        dict with keys:
            - precision: float
            - recall: float
    """

    precision = []
    recall = []

    for golden_ids, retrieved_ids in golden_and_retrieved_sources:
        matched = set(retrieved_ids) & set(golden_ids)
        if golden_ids:
            # if there are golden ids, we can calculate normal precision and recall
            if retrieved_ids:
                precision.append(len(matched) / (len(retrieved_ids)))
                recall.append(len(matched) / (len(golden_ids)))
            else:
                recall.append(0)
        else:
            # otherwise, we don't record recall
            if retrieved_ids:
                precision.append(0)
            else:
                precision.append(1)

    return {
        "precision": sum(precision) / len(precision),
        "recall": sum(recall) / len(recall),
    }
