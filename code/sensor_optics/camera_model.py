"""OpenCV models shared by the calibrator and the sensor layout optimizer. Pixel centers start at (0, 0)."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import brentq


class Camera:
    def __init__(self, model, size, K, D):
        self.model = model
        self.size = w, h = tuple(size)
        self.K = np.asarray(K, dtype=float)
        self.D = np.asarray(D, dtype=float).ravel()
        if (model not in ('pinhole', 'fisheye') or self.K.shape != (3, 3)
                or self.D.size != (4 if model == 'fisheye' else 5)
                or not np.isfinite(self.K).all() or not np.isfinite(self.D).all()
                or not all(isinstance(i, int) and i >= 2 for i in self.size)):
            raise ValueError('无效的模型、图像尺寸、K 或 D')
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[:2, 2]
        if (min(fx, fy) <= 0 or not (0 <= cx < w and 0 <= cy < h)
                or not np.allclose(self.K, [[fx, 0, cx], [0, fy, cy], [0, 0, 1]])):
            raise ValueError('内参异常，检查标定板角度、图像尺寸和主点')
        # Reject non-invertible edge fits instead of reporting spurious FOVs.
        grid = np.stack(np.meshgrid(np.linspace(-.5, w-.5, 41),
                                    np.linspace(-.5, h-.5, 31)), axis=-1)
        rays = self.unproject(grid)
        self.max_radius = np.linalg.norm(rays, axis=-1).max()
        r = np.linspace(0, self.max_radius, 1025)
        if model == 'fisheye':
            r = np.arctan(r)
            k = self.D
        else:
            k = self.D[[0, 1, 4]]
        deriv = 1 + sum((2*i+3)*v*r**(2*i+2) for i, v in enumerate(k))
        if np.min(deriv) <= 0:
            raise ValueError('边缘径向投影不单调，请补拍四角或更换模型')

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        for note in data.get('warnings', []):
            print('标定提示:', note)
        return cls(data['model'], data['image_size'], data['K'], data['D'])

    def project(self, xy):
        """Normalized (right, down) coordinates -> distorted image pixels."""
        x, y = np.moveaxis(np.asarray(xy), -1, 0)
        r2 = x*x + y*y
        if self.model == 'fisheye':
            r = np.sqrt(r2)
            theta = np.arctan(r)
            k1, k2, k3, k4 = self.D
            t = theta**2
            scale = np.divide(theta, r, out=np.ones_like(r), where=r > 0)
            scale *= 1 + t*(k1 + t*(k2 + t*(k3 + t*k4)))
            u, v = x*scale, y*scale
        else:
            k1, k2, p1, p2, k3 = self.D
            scale = 1 + r2*(k1 + r2*(k2 + r2*k3))
            u = x*scale + 2*p1*x*y + p2*(r2 + 2*x*x)
            v = y*scale + 2*p2*x*y + p1*(r2 + 2*y*y)
        return np.stack((u*self.K[0, 0]+self.K[0, 2], v*self.K[1, 1]+self.K[1, 2]), axis=-1)

    def unproject(self, pixels):
        pixels = np.ascontiguousarray(pixels, dtype=float)
        pts = pixels.reshape(-1, 1, 2)
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10)
        if self.model == 'fisheye':
            xy = cv2.fisheye.undistortPoints(pts, self.K, self.D, criteria=criteria)
        else:
            xy = cv2.undistortPointsIter(pts, self.K, self.D, None, None, criteria)
        xy = xy.reshape(pixels.shape)
        error = np.linalg.norm(self.project(xy) - pixels, axis=-1)
        if not np.isfinite(error).all() or error.max() > .05 or np.abs(xy).max() > 1e4:
            raise ValueError('像素反投影失败，检查边缘角点覆盖或更换模型')
        return xy

    def limits(self, axis, fraction=1.):
        """Signed angles where rays in an optical-axis plane leave the image."""
        idx = ('horizontal', 'vertical').index(axis)
        vec = np.eye(2)[idx]
        mid = (self.size[idx]-1)/2
        half = self.size[idx]*fraction/2
        def offset(t):
            return self.project(t*vec)[idx]-mid
        if abs(offset(0)) >= half:
            raise ValueError('目标占比太小或主点偏离中心太远')
        # Find the first crossing, avoiding any polynomial fold beyond the frame.
        ts = np.linspace(0, self.max_radius*1.01, 513)
        result = []
        for sign in (-1, 1):
            def residual(t):
                return sign*offset(sign*t)-half
            hits = np.flatnonzero(sign*(self.project(sign*ts[:, None]*vec)[:, idx]-mid) >= half)
            if not hits.size:
                raise ValueError('无法确定视场边缘')
            result.append(sign*np.arctan(brentq(residual, 0, ts[hits[0]])))
        return np.array(result)

    def fov(self):
        w, h = self.size
        angles = {a: float(np.rad2deg(np.ptp(self.limits(a))))
                  for a in ('horizontal', 'vertical')}
        corners = self.unproject(np.array([[0, 0], [w, h], [w, 0], [0, h]])-.5)
        rays = np.column_stack([corners, np.ones(4)])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        for name, i in [('diagonal', 0), ('diagonal_other', 2)]:
            angles[name] = float(np.rad2deg(np.arccos(np.clip(rays[i] @ rays[i+1], -1, 1))))
        return angles
