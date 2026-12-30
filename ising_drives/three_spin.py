"""Direct three-spin sampler and fidelity evaluation."""
import numpy as np


def state(gamma, beta):
    s = 1 - 2 * ((np.arange(8)[:, None] >> np.arange(3)) & 1)
    bonds = s[:, 0] * s[:, 1] + s[:, 1] * s[:, 2]
    rx = np.array([[np.cos(beta / 2), -1j * np.sin(beta / 2)],
                   [-1j * np.sin(beta / 2), np.cos(beta / 2)]])
    v = np.kron(np.kron(rx, rx), rx) @ np.exp(-1j * gamma * bonds / 2) / np.sqrt(8)
    return bonds, v


def target(bonds, h):
    w = np.exp(-h * bonds)
    return w / np.linalg.norm(w)


def metrics(v, e):
    loss = np.sum(np.abs(v - np.vdot(e, v) * e) ** 2)
    tv = .5 * np.sum(np.abs(np.abs(v) ** 2 - np.abs(e) ** 2))
    return loss, tv
