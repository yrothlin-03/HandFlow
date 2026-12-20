# Source: https://github.com/leorebensabath/HandMDM/blob/main/TMR/src/model/metrics.py
# (nearest_psd / FID come from https://github.com/Mathux/ACTOR/blob/master/src/evaluate/action2motion/evaluate.py)
#
# Adaptations:
#   - Only the functions used by HandMDM's eval.py are kept: retrieval metrics motion->GT motions
#     (m2m) and motion->text (m2t), rank computation with tie averaging, FID; plus
#     all_contrastive_metrics (text<->motion, TMR's validation metric during training).
#     The action-retrieval variants and print_latex_metrics are not ported.
#   - contrastive_metrics: the debug code that pickled the ranks to a hard-coded path of the
#     authors' cluster when the rank count was wrong is replaced by a plain assertion.
#   - Commented-out dead code in calculate_frechet_distance is removed.
# The computations themselves are unchanged.

import numpy as np
import yaml


def save_metric(path, metrics, metric_str=None):
    strings = yaml.dump(metrics, indent=4, sort_keys=False)
    if metric_str is not None:
        strings += f"\n{metric_str}"
    with open(path, "w") as f:
        f.write(strings)


# ---------------------------------------------------------------- Retrieval (R@k)

def all_contrastive_metrics_motion_to_gt_motions(sims, texts, rounding=2, return_cols=False):
    # sims[i, j]: similarity between generated motion i and ground-truth motion j.
    # Every ground-truth motion with the same text as i counts as a correct answer.
    text_arr = np.array([texts])
    text_equality_matrix = text_arr == text_arr.T

    m2m, m2m_cols, m2m_gt_cols = contrastive_metrics(
        sims, text_equality_matrix, 0.99, return_cols=True, rounding=rounding, return_gt_cols=True
    )

    all_m = {f"m2m/{key}": val for key, val in m2m.items()}
    all_m["m2m/len"] = float(len(sims))
    if return_cols:
        return all_m, m2m_cols, m2m_gt_cols
    return all_m


def all_contrastive_metrics_motion_to_text(sims, texts, unique_texts, rounding=2, return_cols=False):
    # sims[i, j]: similarity between generated motion i and unique text j.
    text_arr = np.array([texts])
    unique_texts_arr = np.array([unique_texts])
    text_gt_matrix = 1 * (unique_texts_arr == text_arr.T)

    m2t, m2t_cols, m2t_gt_cols = contrastive_metrics(
        sims, text_gt_matrix, 0.99, return_cols=True, rounding=rounding, return_gt_cols=True
    )

    all_m = {f"m2t/{key}": val for key, val in m2t.items()}
    all_m["m2t/len"] = float(len(sims))
    if return_cols:
        return all_m, m2t_cols, m2t_gt_cols
    return all_m


def all_contrastive_metrics(sims, emb=None, threshold=None, rounding=2, return_cols=False):
    # sims[i, j]: similarity between text i and motion j (TMR validation, verbatim).
    # Texts whose sentence embeddings are closer than `threshold` count as the same text.
    text_selfsim = None
    if emb is not None:
        text_selfsim = emb @ emb.T

    t2m_m, t2m_cols = contrastive_metrics(sims, text_selfsim, threshold, return_cols=True, rounding=rounding)
    m2t_m, m2t_cols = contrastive_metrics(sims.T, text_selfsim, threshold, return_cols=True, rounding=rounding)

    all_m = {}
    for key in t2m_m:
        all_m[f"t2m/{key}"] = t2m_m[key]
        all_m[f"m2t/{key}"] = m2t_m[key]

    all_m["t2m/len"] = float(len(sims))
    all_m["m2t/len"] = float(len(sims[0]))
    if return_cols:
        return all_m, t2m_cols, m2t_cols
    return all_m

def contrastive_metrics(
    sims,
    text_selfsim=None,
    threshold=None,
    return_cols=False,
    return_gt_cols=False,
    rounding=2,
    break_ties="averaging",
):
    n, m = sims.shape
    num_queries = n

    dists = -sims
    sorted_dists = np.sort(dists, axis=1)

    if text_selfsim is not None and threshold is not None:
        # several correct answers per query: take the best-scored one as GT
        idx = np.argwhere(text_selfsim >= threshold)
        partition = np.unique(idx[:, 0], return_index=True)[1]
        gt_dists = np.minimum.reduceat(dists[tuple(idx.T)], partition)
        gt_dists = gt_dists[:, None]
    else:
        # GT is in the diagonal
        gt_dists = np.diag(dists)[:, None]

    gt_cols = np.where(dists == gt_dists)[1]

    rows, cols = np.where((sorted_dists - gt_dists) == 0)  # find column position of GT

    # if there are ties
    if rows.size > num_queries:
        assert np.unique(rows).size == num_queries, "issue in metric evaluation"
        if break_ties == "optimistically":
            cols = break_ties_optimistically(sorted_dists, gt_dists)
        elif break_ties == "averaging":
            cols = break_ties_average(sorted_dists, gt_dists)

    assert cols.size == num_queries, f"expected ranks to match queries ({cols.size} vs {num_queries})"

    if return_cols:
        if return_gt_cols:
            return cols2metrics(cols, num_queries, rounding=rounding), cols, gt_cols
        return cols2metrics(cols, num_queries, rounding=rounding), cols
    return cols2metrics(cols, num_queries, rounding=rounding)


def break_ties_average(sorted_dists, gt_dists):
    # fast implementation, based on this code:
    # https://stackoverflow.com/a/49239335
    locs = np.argwhere((sorted_dists - gt_dists) == 0)

    # Find the split indices
    steps = np.diff(locs[:, 0])
    splits = np.nonzero(steps)[0] + 1
    splits = np.insert(splits, 0, 0)

    # Compute the result columns
    summed_cols = np.add.reduceat(locs[:, 1], splits)
    counts = np.diff(np.append(splits, locs.shape[0]))
    return summed_cols / counts


def break_ties_optimistically(sorted_dists, gt_dists):
    rows, cols = np.where((sorted_dists - gt_dists) == 0)
    _, idx = np.unique(rows, return_index=True)
    return cols[idx]


def cols2metrics(cols, num_queries=None, rounding=2):
    # cols: 0-based rank of the correct answer for each query
    metrics = {}
    vals = [str(x).zfill(2) for x in [1, 2, 3, 5, 10]]

    if num_queries is None:
        num_queries = len(cols)
    for val in vals:
        metrics[f"R{val}"] = 100 * float(np.sum(cols < int(val))) / num_queries

    metrics["MedR"] = float(np.median(cols) + 1)

    if rounding is not None:
        for key in metrics:
            metrics[key] = round(metrics[key], rounding)
    return metrics


# ---------------------------------------------------------------- FID

def nearest_psd(matrix):
    # Eigenvalue decomposition, negative eigenvalues set to zero
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    eigenvalues[eigenvalues < 0] = 0
    return eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T


def calculate_activation_statistics(activations, normalize=False):
    activations = activations.cpu().numpy()
    if normalize:
        activations = activations / np.linalg.norm(activations, axis=-1)[:, None]
    mu = np.mean(activations, axis=0)
    sigma = np.cov(activations, rowvar=False)
    return mu, nearest_psd(sigma)


def calculate_fid(statistics_1, statistics_2):
    return calculate_frechet_distance(statistics_1[0], statistics_1[1],
                                      statistics_2[0], statistics_2[1])


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Frechet distance between N(mu1, sigma1) and N(mu2, sigma2):
    d^2 = ||mu1 - mu2||^2 + Tr(sigma1 + sigma2 - 2 * sqrt(sigma1 @ sigma2)).
    Stable version by Dougal J. Sutherland.
    """
    from scipy import linalg

    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert mu1.shape == mu2.shape, "Training and test mean vectors have different lengths"
    assert sigma1.shape == sigma2.shape, "Training and test covariances have different dimensions"

    diff = mu1 - mu2

    # Product might be almost singular
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if not np.isfinite(covmean).all():
        print(f"fid calculation produces singular product; adding {eps} to diagonal of cov estimates")
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    tr_covmean = np.trace(covmean)

    # Numerical error might give slight imaginary component
    if np.iscomplexobj(tr_covmean):
        tr_covmean = tr_covmean.real

    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean
