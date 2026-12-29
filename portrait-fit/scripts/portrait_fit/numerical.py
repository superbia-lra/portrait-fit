"""Continuous subproblem of the surface fit, with frozen correspondences."""
from dataclasses import dataclass
from time import monotonic

import cv2
import numpy as np
from scipy.optimize import least_squares


# Pose = Rodrigues rotation, translation, log(f / reference f), expression.
# A closed jaw is a valid rest state. Limit extreme eye and lip movements.
MAX_NFEV = 80
EXPRESSION_SD = np.array([.34, .65, .30, .60, .38])
POSE_LO = np.array([-np.inf] * 5 + [18., np.log(.55 / 1.4), 0., -.80, -.32, -1.4, -.9])
POSE_HI = np.array([np.inf] * 6 + [np.log(4.2 / 1.4), 1.15, 1.3, .95, 1.4, .9])


def check_time(deadline):
    if monotonic() >= deadline:
        raise TimeoutError("time_budget")


def unpack(K0, pose):
    K = K0.copy()
    K[:2, :2] *= np.exp(pose[6])
    R = cv2.Rodrigues(pose[:3])[0]
    return K, R, pose[3:6]


@dataclass
class Block:
    """Subset of visible anchors with their interpolated displacement fields."""
    K0: np.ndarray
    ids: np.ndarray
    xyz: np.ndarray
    directions: np.ndarray  # (landmark, xyz, identity + expression)
    xy: np.ndarray
    sigma: float
    weights: np.ndarray
    prior: float

    def evaluate(self, beta, pose):
        """Exact residual/Jacobian for isotropic pseudo-Huber reprojection loss."""
        K, R, t = unpack(self.K0, pose)
        points = self.xyz + self.directions @ np.r_[beta, pose[7:]]
        if (points @ R[2] + t[2] <= 0).any():
            raise ValueError("behind_camera")
        uv, jac = cv2.projectPoints(points, pose[:3], t, K, None)
        uv = uv.reshape(-1, 2)
        # Translation derivatives are derivatives w.r.t. camera-space points.
        # Rotate each control's world-space field into that frame once.
        rigid = jac[:, :6].reshape(-1, 2, 6)
        shape = (rigid[:, :, 3:6] @ R) @ self.directions
        df = (uv - K[:2, 2])[:, :, None]
        J = np.concatenate((shape[:, :, :len(beta)], rigid, df, shape[:, :, len(beta):]), axis=2)
        e = (uv - self.xy) / self.sigma
        r = np.sqrt(1. + np.sum(e*e, axis=1))
        # ||a e||^2 = 2 w (sqrt(1 + ||e||^2) - 1). Differentiate a too.
        a = np.sqrt(2. * self.weights / (r + 1.))
        radial = np.einsum("ni,nij->nj", e, J) / (2. * r * (r + 1.))[:, None]
        J -= e[:, :, None] * radial[:, None, :]
        J *= (a / self.sigma)[:, None, None]
        return (a[:, None] * e).ravel(), J.reshape(2 * len(e), -1)


def solve(beta, poses, blocks, deadline, *, camera, shape, expression, focal):
    """Trust-region solve on the requested subset of an arrowhead Jacobian.

    Fixed variables never enter the optimizer, including calibrated cameras and
    the identity coefficients in independent alignment. Priors are quadratic.
    """
    n = len(beta)
    x = np.r_[beta, poses.ravel()]
    varying = np.r_[np.full(n, shape),
                    np.tile([camera] * 6 + [camera and focal] + [expression] * 5, len(blocks))]
    if not varying.any():
        return beta, poses, 0., 0.
    lo = np.r_[np.full(n, -3.), np.tile(POSE_LO, len(blocks))]
    hi = np.r_[np.full(n, 3.), np.tile(POSE_HI, len(blocks))]
    penalties = np.array([b.prior for b in blocks])[:, None] * np.r_[np.zeros(6), 1/.58, 1/EXPRESSION_SD]
    prior = np.r_[np.full(n, 1.05), penalties.ravel()]
    length = sum(2 * len(b.ids) for b in blocks)
    jacobian = np.zeros((length + len(x), len(x)))
    np.fill_diagonal(jacobian[length:], prior)
    residual = np.empty(length + len(x))

    def evaluate(value):
        check_time(deadline)
        x[varying] = value
        start = 0
        for i, block in enumerate(blocks):
            local = slice(n + 12*i, n + 12*(i+1))
            error, J = block.evaluate(x[:n], x[local])
            end = start + len(error)
            residual[start:end] = error
            jacobian[start:end, :n] = J[:, :n]
            jacobian[start:end, local] = J[:, n:]
            start = end
        residual[length:] = x * prior
        return residual.copy()

    # least_squares always calls fun(x) before jac(x) for each accepted state.
    initial = evaluate(x[varying])
    result = least_squares(evaluate, x[varying], jac=lambda _: jacobian[:, varying],
                           x_scale="jac", bounds=(lo[varying], hi[varying]),
                           ftol=1.e-6, xtol=1.e-7, gtol=1.e-6, max_nfev=MAX_NFEV)
    check_time(deadline)
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("continuous_solve_failed")
    x[varying] = result.x
    return x[:n], x[n:].reshape(-1, 12), float(initial @ initial / 2), float(result.cost)
