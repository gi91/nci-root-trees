"""Shared clustering and group-balanced root selection."""

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def unique_columns(paths):
    """Keep the first occurrence of each exactly equal predictor path."""
    return np.sort(np.unique(paths.T, axis=0, return_index=True)[1])


def cluster_labels(correlation, cutoff):
    if len(correlation) == 1:
        return np.ones(1, dtype=int)
    distance = squareform(np.clip(1 - abs(correlation), 0, 1), checks=False)
    return fcluster(linkage(distance, method="complete"), 1 - cutoff, criterion="distance")


def balanced_roots(associations, correlation, labels):
    """Return root indexes and flag targets for which every group score is zero."""
    absolute = abs(associations)
    _, first = np.unique(labels, return_index=True)
    members = labels[:, None] == labels[np.sort(first)]
    averages = members / members.sum(axis=0)
    group_associations = averages.T @ absolute
    cross_links = averages.T @ abs(correlation) @ averages
    np.fill_diagonal(cross_links, 0.)
    scores = group_associations * (cross_links @ group_associations)
    winners = members[:, scores.argmax(axis=0)]
    best_in_group = np.where(winners, absolute, -np.inf).argmax(axis=0)
    fallback = scores.max(axis=0) == 0
    return np.where(fallback, absolute.argmax(axis=0), best_in_group), fallback
