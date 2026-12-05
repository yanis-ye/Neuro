"""Bounded, seeded covariance-matrix adaptation with common random draws."""

import math

import numpy as np


def reflect(samples, limit):
    position = (samples+limit) % (4*limit)
    return limit-np.abs(position-2*limit)


def cma_es(evaluate, start, limit, seed, generations=140, population=12):
    """Positive-weight CMA-ES with mirrored bound handling and rank-μ updates."""
    rng = np.random.default_rng(seed)
    mean = np.asarray(start, dtype=float).copy()
    n = mean.size
    mu = population//2
    weights = np.log(mu+0.5)-np.log(np.arange(1, mu+1))
    weights /= weights.sum()
    eff = 1/(weights @ weights)
    c_sigma = (eff+2)/(n+eff+5)
    c_c = (4+eff/n)/(n+4+2*eff/n)
    c_one = 2/((n+1.3)**2+eff)
    c_mu = min(1-c_one, 2*(eff-2+1/eff)/((n+2)**2+eff))
    damping = 1+2*max(0, math.sqrt((eff-1)/(n+1))-1)+c_sigma
    chi = math.sqrt(n)*(1-1/(4*n)+1/(21*n*n))
    covariance = np.eye(n)
    path_sigma = np.zeros(n)
    path_c = np.zeros(n)
    sigma = 0.63*limit
    best = mean.copy()
    rates, margins = evaluate(best[None, :])
    best_score = (rates[0], margins[0])
    history = []

    for generation in range(1, generations+1):
        eigvals, eigvecs = np.linalg.eigh(covariance)
        axes = np.sqrt(np.maximum(eigvals, 1e-13))
        transform = eigvecs*axes
        inverse_root = (eigvecs/axes) @ eigvecs.T
        candidates = reflect(mean+sigma*(rng.normal(size=(population, n)) @ transform.T), limit)
        rates, margins = evaluate(candidates)
        order = np.lexsort((-margins, -rates))
        winner = order[0]
        score = (rates[winner], margins[winner])
        if score > best_score:
            best, best_score = candidates[winner].copy(), score
        elites = candidates[order[:mu]]
        steps = (elites-mean)/sigma
        drift = weights @ steps
        mean = weights @ elites
        path_sigma = ((1-c_sigma)*path_sigma
                      + math.sqrt(c_sigma*(2-c_sigma)*eff)*(inverse_root @ drift))
        change = np.linalg.norm(path_sigma)/chi
        reliable = change/math.sqrt(1-(1-c_sigma)**(2*generation)) < 1.4+2/(n+1)
        path_c = ((1-c_c)*path_c + reliable*math.sqrt(c_c*(2-c_c)*eff)*drift)
        correction = 0 if reliable else c_c*(2-c_c)
        covariance = ((1-c_one-c_mu+c_one*correction)*covariance
                      + c_one*np.outer(path_c, path_c) + c_mu*(steps.T*weights) @ steps)
        sigma = max(1e-7*limit, sigma*math.exp(c_sigma/damping*(change-1)))
        history.append((generation, float(best_score[0]), float(best_score[1]), sigma))
    return best, history
