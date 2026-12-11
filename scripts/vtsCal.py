"""2-D mirror-based visual tactile sensor layout optimization.

Run: python tactile_sensor_cad_angle_optimization.py
Dependencies: numpy scipy matplotlib shapely
All distances in mm; angles in radians internally.
Mirror starts exactly at (0,0). The coincident left endpoint is treated as a limiting ray when LEFT_IMAGING_INSET=0.
It retains the simplified layer geometry (no acrylic/refraction).
Includes 3-D pixel-wise camera ray tracing based on the optimized layout.
Camera-view dimensions and lens-axis orientation are configurable.
"""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Arc
from scipy.optimize import differential_evolution, NonlinearConstraint
from shapely.geometry import Polygon, LineString

# ===================== User configuration =====================
L = 20.0
h = 4.0
CAMERA_FOV = 160.0  # full FOV in the 2-D section, NOT diagonal FOV
CAMERA_BODY_LENGTH = 10
CAMERA_BODY_THICKNESS = 10
CAMERA_CLEARANCE = 0.5
OPTICAL_CLEARANCE = 0.2  # camera body to mirror-to-contact ray bundle (mm)
CAMERA_MIN_Y = -h      # camera may extend down to the elastomer bottom (mm)

# Projection: pinhole / equidistant / equisolid / stereographic / orthographic
LENS_MODEL = 'equidistant'
TARGET_UTILIZATION = 0.90
w_fov = 0.5

# Same geometric assumptions as the preceding program
LEFT_IMAGING_INSET = 0.0  # mm; positive values exclude the degenerate left edge
MIRROR_START = np.array([0.0, 0.0])  # fixed physical mirror start
C_M = 1.0
C_X = 1.0
C_Y = 1.0
MIRROR_MARGIN = 0.5  # right end only; left end fixed at origin
THETA_MAX = 30.0
THETA_REF = 30.0
w_area, w_theta, w_mirror, w_distance = 1.0, 0.3, 0.1, 0.1
# Size objective: independent height/width (default), or legacy area.
SIZE_MODE = "height_width"  # "height_width" / "area"
w_height, w_width = 1.0, 0.2

# ===================== 3-D camera-view configuration =====================
# z is the out-of-section direction. Dimensions below are NOT inferred
# from the 2-D optimization. Set them to the actual hardware dimensions.
SENSOR_WIDTH = 20.0             # mm, transverse dimension of sensing plane
MIRROR_WIDTH = 21.0             # mm, transverse clear mirror aperture
IMAGE_WIDTH = 1024               # pixels
IMAGE_HEIGHT = 768              # pixels
FOV_AXIS = 'horizontal'         # orientation of the original x-y section
CAMERA_Z = 0.0                  # mm, transverse camera offset (no yaw/roll)
MIRROR_Z = 0.0                  # mm, transverse mirror center
GRID_SPACING = 2.0              # mm, diagnostic surface texture
SHOW_DIRECT_VIEW = True        # True: include direct (non-mirror) surface hits



def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def project(delta, model):
    """Signed ideal image coordinate divided by focal length.

    All models here are used only for rays in the forward hemisphere.
    """
    if model == 'pinhole':
        return np.tan(delta)
    if model == 'equidistant':
        return delta
    if model == 'equisolid':
        return 2 * np.sin(delta / 2)
    if model == 'stereographic':
        return 2 * np.tan(delta / 2)
    if model == 'orthographic':
        return np.sin(delta)
    raise ValueError(f'Unknown projection: {model}')


def camera_rectangle(C, alpha):
    """Optical center C is the midpoint of the front face; no back offset."""
    u = np.array([np.cos(alpha), np.sin(alpha)])
    v = np.array([-u[1], u[0]])
    b = C - CAMERA_BODY_LENGTH * u
    t = CAMERA_BODY_THICKNESS / 2
    return np.array([C-t*v, C+t*v, b+t*v, b-t*v])


class LayoutModel:
    def __init__(self, fov=CAMERA_FOV, lens=LENS_MODEL, target=TARGET_UTILIZATION, weight=w_fov, size_mode=SIZE_MODE, left_inset=LEFT_IMAGING_INSET):
        if not 0 < fov < 180:
            raise ValueError('Full section FOV must lie in (0, 180) degrees.')
        if not 0 < target <= 1 or weight < 0:
            raise ValueError('Target must be in (0, 1]; weight must be nonnegative.')
        if min(L, h, CAMERA_BODY_LENGTH, CAMERA_BODY_THICKNESS, THETA_REF) <= 0:
            raise ValueError('Dimensions and reference angle must be positive.')
        if min(C_M, C_X, C_Y, MIRROR_MARGIN) < 0 or min(CAMERA_CLEARANCE, OPTICAL_CLEARANCE) <= 0:
            raise ValueError('Mechanical and optical clearances must be positive; other gaps must be nonnegative.')
        if not 0 <= left_inset < L or size_mode not in ('height_width', 'area'):
            raise ValueError('Require 0 <= left inset < L and a valid size mode.')
        if not 0 <= THETA_MAX < 90 or min(w_area,w_height,w_width,w_theta,w_mirror,w_distance) < 0:
            raise ValueError('Invalid angle limit or objective weight.')
        self.size_mode = size_mode
        self.left_inset = left_inset
        self.P = np.array([[left_inset, 0.], [L, 0.]])
        self.O = self.P.mean(axis=0)
        self.elastomer = np.array([[0.,0.],[L,0.],[L,-h],[0.,-h]])
        self.el_poly = Polygon(self.elastomer)
        self.phi = np.deg2rad(fov)
        self.lens, self.target, self.weight = lens, target, weight
        self.edge = float(project(self.phi/2, lens))

    def geometry(self, z):
        return self._geometry(tuple(float(x) for x in z))

    @lru_cache(maxsize=1024)
    def _geometry(self, z):
        xv, yv, beta = z
        Cv = np.array([xv, yv])
        n = np.array([-np.sin(beta), np.cos(beta)])
        M0 = MIRROR_START.copy()
        q = M0 @ n
        s = Cv @ n - q
        C = Cv - 2*s*n
        d = self.O - Cv
        D = np.linalg.norm(d)
        if D < 1e-10:
            return None
        uv = d / D
        gamma = np.arctan2(uv[1], uv[0])
        theta = abs(wrap_angle(gamma + np.pi/2))
        uc = uv - 2*(uv @ n)*n
        alpha = np.arctan2(uc[1], uc[0])

        # End-point rays and required full symmetric FOV.
        rays = self.P - Cv
        delta = wrap_angle(np.arctan2(rays[:,1], rays[:,0]) - gamma)
        half_fov = np.max(np.abs(delta))
        # Reject backward rays before evaluating the ideal projection.
        if half_fov >= np.pi/2 - 1e-10:
            return None
        # Normalize sensor coordinate to [-1, 1] across the full FOV.
        image_x = project(delta, self.lens) / self.edge
        eta = abs(image_x[1] - image_x[0]) / 2
        # No clipping: coverage is enforced separately by hard constraints.
        den = rays @ n
        if np.any(np.abs(den) < 1e-10):
            return None
        ts = -s / den
        # The leftmost limiting ray meets the mirror at the origin when inset=0.
        if s <= 0 or np.any(ts <= 0) or np.any(ts > 1 + 1e-9):
            return None
        if self.left_inset == 0:
            ts[0] = 1.0
        elif ts[0] >= 1:
            return None
        if ts[1] >= 1:
            return None
        Q = Cv + ts[:,None]*rays
        if self.left_inset == 0:
            Q[0] = M0
        tangent = np.array([np.cos(beta), np.sin(beta)])
        left_s, right_s = (Q-M0) @ tangent
        if left_s < -1e-8 or right_s <= left_s + 1e-9:
            return None
        M1 = Q[1] + MIRROR_MARGIN*tangent
        Lm = right_s + MIRROR_MARGIN

        cam = camera_rectangle(C, alpha)
        cam_poly = Polygon(cam)
        d_mirror = cam_poly.distance(LineString([M0,M1]))
        d_elastomer = cam_poly.distance(self.el_poly)
        # Mirror-to-contact ray bundle: union of all reflected rays in 2-D.
        # Check the entire quadrilateral, not only its two boundary rays.
        region_points = [self.P[0], self.P[1], Q[1]]
        if self.left_inset > 0:
            region_points.append(Q[0])
        optical_region = Polygon(region_points)
        if not optical_region.is_valid or optical_region.area < 1e-10:
            return None
        d_optical = cam_poly.distance(optical_region)
        camera_min_y = float(cam[:, 1].min())
        # C-to-mirror rays are in the forward half-plane, while the body
        # extends backward from C. Thus no additional occlusion can occur
        # on that leg in this ideal front-face camera model.
        span = np.ptp(np.vstack([self.elastomer, cam, C, M0, M1]), axis=0)
        tc = -s / ((self.O-Cv) @ n)
        Qc = Cv + tc*(self.O-Cv)
        return dict(C=C, Cv=Cv, alpha=alpha, beta=beta, theta=theta,
                    q=q, s=s, n=n, Q=Q, Qc=Qc, ts=ts, M0=M0, M1=M1,
                    Lm=Lm, cam=cam, width=span[0], height=span[1],
                    area=span[0]*span[1], D=D, half_fov=half_fov,
                    delta=delta, image_x=image_x, eta=eta,
                    d_mirror=d_mirror, d_elastomer=d_elastomer,
                    d_optical=d_optical, camera_min_y=camera_min_y)

    def objective(self, z):
        d = self.geometry(z)
        if d is None:
            return 1e12
        if self.size_mode == 'height_width':
            size = w_height*(d['height']/L)**2 + w_width*(d['width']/L)**2
        else:
            size = w_area*d['area']/L**2
        return (size
                + w_theta*(d['theta']/np.deg2rad(THETA_REF))**2
                + w_mirror*(d['Lm']/L)**2
                + w_distance*(d['D']/L)**2
                + self.weight*(d['eta']-self.target)**2)

    def constraints(self, z):
        """Nonnegative residuals indicate feasibility; no soft penalties."""
        d = self.geometry(z)
        if d is None:
            return np.full(13, -1e6)
        t0,t1 = d['ts']
        eps = 1e-7
        return np.array([d['s']-C_M, d['C'][0]-L-C_X, d['C'][1]-C_Y,
                         self.phi/2-d['half_fov'], np.deg2rad(THETA_MAX)-d['theta'],
                         d['d_mirror']-CAMERA_CLEARANCE,
                         d['d_elastomer']-CAMERA_CLEARANCE,
                         d['d_optical']-OPTICAL_CLEARANCE,
                         d['camera_min_y']-CAMERA_MIN_Y,
                         t0-eps, t1-eps, (1.-t0 if self.left_inset == 0 else 1.-eps-t0), 1-eps-t1])

    def optimize(self):
        bounds = [(-L, 2*L), (1e-6, 3*L), tuple(np.deg2rad([5.,75.]))]
        constraint = NonlinearConstraint(self.constraints, 0., np.inf)
        result = differential_evolution(self.objective, bounds,
                     constraints=(constraint,), seed=42, popsize=20,
                     maxiter=1200, tol=1e-8, polish=False)
        best = self.geometry(result.x)
        if best is None or np.min(self.constraints(result.x)) < -1e-7:
            raise RuntimeError('No feasible layout found. Adjust bounds or constraints.')
        if not result.success:
            print('Warning: search stopped before convergence; best feasible result shown.')
        return best, result

    def plot(self, d, output, show=True):
        fig, ax = plt.subplots(figsize=(10, 6.5))
        C, Cv, M0, M1 = d['C'], d['Cv'], d['M0'], d['M1']
        alpha, beta, n = d['alpha'], d['beta'], d['n']
        ax.add_patch(MplPolygon(self.elastomer, facecolor='#c6e1ef', edgecolor='#367b9e', lw=1.5))
        # Light fill identifies the forbidden optical bundle without extra labels.
        ax.add_patch(MplPolygon([self.P[0], self.P[1], d['Q'][1]] + ([d['Q'][0]] if self.left_inset > 0 else []),
                                facecolor='#f2b75d', edgecolor='none', alpha=.14, zorder=0))
        ax.text(L/2, -h/2, 'Elastomer', ha='center', va='center', color='#205f80')
        for P, Q in zip(self.P, d['Q']):
            ax.plot(*np.array([Cv, Q]).T, '--', color='#999999', lw=1)
            ax.plot(*np.array([C,Q,P]).T, color='#d97706', lw=1.5)
        ax.plot(*np.array([C,d['Qc'],self.O]).T, color='#b42318', lw=1.6)
        ax.plot(*np.array([M0,M1]).T, color='#444444', lw=4, solid_capstyle='butt')
        ax.add_patch(MplPolygon(d['cam'], facecolor='#dddddd', edgecolor='#444444', lw=1.5))
        ax.text(*d['cam'].mean(axis=0), f'Camera\n{CAMERA_BODY_LENGTH:g} × {CAMERA_BODY_THICKNESS:g} mm',
                ha='center', va='center', rotation=((np.rad2deg(alpha)+90)%180)-90, fontsize=9)
        ax.scatter(*M0, c='#444444', s=25, zorder=5)
        ax.annotate('$M_0=(0,0)$', M0, xytext=(5,-17), textcoords='offset points', fontsize=9)
        ax.scatter(*C, c='#b42318', s=30, zorder=5)
        # CAD datum B: the lower of the two rear-face corners.
        B = d['cam'][2 + int(np.argmin(d['cam'][2:,1]))]
        xb, yb = map(float, B)
        xdim_y = min(-h, float(d['cam'][:,1].min())) - 2.7
        ydim_x = max(float(d['cam'][:,0].max()), xb) + 1.1
        dimcolor = '#9f1d18'
        ax.annotate('$C$', C, xytext=(8,5), textcoords='offset points', color=dimcolor)
        ax.scatter(*B, c=dimcolor, s=34, edgecolor='white', linewidth=.6, zorder=8)
        ax.annotate('$B$', B, xytext=(7,6), textcoords='offset points', color=dimcolor, fontsize=11, zorder=9)
        ax.plot([0,0],[-h,xdim_y], ':', color=dimcolor, lw=.8)
        ax.plot([xb,xb],[yb,xdim_y], ':', color=dimcolor, lw=.8)
        ax.annotate('', (xb,xdim_y), (0,xdim_y),
                    arrowprops=dict(arrowstyle='<->', color=dimcolor, lw=1.05))
        ax.text(xb/2,xdim_y-.25,rf'$x_B={xb:.2f}$ mm',
                ha='center',va='top',color=dimcolor,fontsize=10)
        ax.plot([xb,ydim_x],[yb,yb], ':', color=dimcolor, lw=.8)
        ax.plot([L,ydim_x],[0,0], ':', color=dimcolor, lw=.8)
        if abs(yb) > 1e-8:
            ax.annotate('', (ydim_x,yb), (ydim_x,0),
                        arrowprops=dict(arrowstyle='<->',color=dimcolor,lw=1.05))
        ax.text(ydim_x+.26,yb/2,rf'$y_B={yb:.2f}$ mm',rotation=90,
                ha='left',va='center',color=dimcolor,fontsize=10)
        ax.scatter(*Cv, marker='x', c='#6941a5', s=65, zorder=5)
        ax.annotate('$C_v$', Cv, xytext=(-20,8), textcoords='offset points', color='#6941a5')
        # Mirror length (including end margins)
        a,b = M0+1.1*n,M1+1.1*n
        ax.annotate('', b, a, arrowprops=dict(arrowstyle='<->', lw=1))
        for p,q in ((M0,a),(M1,b)):
            ax.plot(*np.array([p,q]).T, color='#666666', lw=.7)
        m=(a+b)/2+.3*n
        ax.text(*m, f'$L_m={d["Lm"]:.2f}$ mm', ha='center', va='bottom', rotation=np.rad2deg(beta), fontsize=10)
        # CAD angle dimensions at their actual reference vertices.
        # Mirror: beta measured counterclockwise from +x at M0.
        rb = 3.0
        beta_deg = float(np.rad2deg(beta))
        ax.add_patch(Arc(M0, 2*rb, 2*rb, theta1=0, theta2=beta_deg,
                         color='#333333', lw=1.15, zorder=7))
        beta_label = M0 + (rb + 1.2)*np.array([np.cos(beta/2), np.sin(beta/2)])
        ax.text(*beta_label, rf'$\beta={beta_deg:.1f}^\circ$',
                ha='left', va='center', fontsize=10, color='#333333', zorder=8,
                bbox=dict(facecolor='white', edgecolor='none', alpha=.82, pad=.8))

        # Camera: use the acute mounting angle at lower rear corner B,
        # between the leftward horizontal and the bottom edge toward the front.
        # The optical-axis alpha remains unchanged in the optimization.
        signed_delta = float(wrap_angle(alpha-np.pi))
        mounting_angle = abs(np.rad2deg(signed_delta))
        ra = min(3.0, 0.68*CAMERA_BODY_LENGTH)
        ax.plot([xb-ra-.65, xb], [yb,yb], color=dimcolor, lw=.9,
                ls='--', zorder=7)
        t1,t2 = sorted([180.,180.+np.rad2deg(signed_delta)])
        ax.add_patch(Arc(B,2*ra,2*ra,theta1=t1,theta2=t2,
                         color=dimcolor,lw=1.2,zorder=8))
        ax.text(xb-ra-.15,yb-.40,rf'$\alpha_B={mounting_angle:.1f}^\circ$',
                ha='center',va='top',color=dimcolor,fontsize=10,zorder=9,
                bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=.8))
        # Full FOV arc (not the orange rays, which are the actual contact boundaries).
        r=2.1
        ax.add_patch(Arc(C,2*r,2*r,theta1=np.rad2deg(alpha-self.phi/2),
                         theta2=np.rad2deg(alpha+self.phi/2),color='#367b9e',lw=1.2))
        for ang in (alpha-self.phi/2,alpha+self.phi/2):
            p=C+r*np.array([np.cos(ang),np.sin(ang)])
            ax.plot(*np.array([C,p]).T, ':', color='#367b9e', lw=.8)
        ax.annotate(rf'$\Phi={np.rad2deg(self.phi):g}^\circ$',C,xytext=(3,40),
                    textcoords='offset points',color='#205f80',fontsize=10)
        y=-h-1.2
        ax.annotate('',(L,y),(0,y),arrowprops=dict(arrowstyle='<->',color='#367b9e'))
        ax.text(L/2,y-.3,f'$l={L:g}$ mm',ha='center',va='top',color='#205f80')
        ax.annotate('',(-1.1,0),(-1.1,-h),arrowprops=dict(arrowstyle='<->',color='#367b9e'))
        ax.text(-1.45,-h/2,f'$h={h:g}$ mm',rotation=90,ha='right',va='center',color='#205f80')
        pts=np.vstack([self.elastomer,d['cam'],C,Cv,M0,M1])
        ax.set_xlim(pts[:,0].min()-3,max(pts[:,0].max()+3,ydim_x+2.0))
        ax.set_ylim(min(pts[:,1].min()-2.5,y-1.5,xdim_y-1.0),pts[:,1].max()+3)
        ax.axhline(CAMERA_MIN_Y, color='#888888', ls='--', lw=.8, zorder=0)
        ax.set_aspect('equal'); ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)')
        ax.grid(ls=':',lw=.55,alpha=.4)
        ax.set_title(f'{self.lens.capitalize()} projection | Image utilization: {d["eta"]:.1%} (target {self.target:.0%})',fontsize=12)
        fig.tight_layout()
        output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
        for ext in ('.png','.pdf'):
            fig.savefig(output.with_suffix(ext),dpi=300,bbox_inches='tight')
        if show:
            plt.show()
        plt.close(fig)



def inverse_projection(radius, lens):
    """Inverse of the original ideal radial projection, in the forward hemisphere."""
    radius = np.asarray(radius, dtype=float)
    if lens == 'pinhole':
        angle = np.arctan(radius)
    elif lens == 'equidistant':
        angle = radius
    elif lens == 'equisolid':
        angle = 2 * np.arcsin(np.clip(radius / 2, 0, 1))
    elif lens == 'stereographic':
        angle = 2 * np.arctan(radius / 2)
    elif lens == 'orthographic':
        angle = np.arcsin(np.clip(radius, 0, 1))
    else:
        raise ValueError(lens)
    valid = (angle < np.pi / 2) & (radius < project(np.pi/2, lens))
    return angle, valid


def extend_3d(p, z=0.0):
    return np.array([p[0], p[1], z], dtype=float)


def simulate_camera(model, d, sensor_width=SENSOR_WIDTH, mirror_width=MIRROR_WIDTH,
                    width=IMAGE_WIDTH, height=IMAGE_HEIGHT, fov_axis=FOV_AXIS,
                    camera_z=CAMERA_Z, mirror_z=MIRROR_Z,
                    grid_spacing=GRID_SPACING, show_direct=SHOW_DIRECT_VIEW):
    """Trace pixel -> finite planar mirror -> actual optimized imaging plane.

    The input d is exactly the output of LayoutModel.optimize(). No change
    is made to the optimizer or to its x-y geometry. A rectangular mirror
    and sensing plane are extruded along z. Square pixels, centered
    principal point, ideal radial lens, no refraction, no housing, and no
    illumination/contact mechanics are assumed.
    """
    if min(sensor_width, mirror_width, grid_spacing) <= 0 or min(width, height) < 2:
        raise ValueError('Widths, grid spacing and image size must be positive.')
    if fov_axis not in ('horizontal', 'vertical'):
        raise ValueError('FOV axis must be horizontal or vertical.')
    if not np.isfinite([sensor_width, mirror_width, grid_spacing, camera_z, mirror_z]).all():
        raise ValueError('Nonfinite camera-view parameter.')

    C = extend_3d(d['C'], camera_z)
    M0 = extend_3d(d['M0'], mirror_z)
    M1 = extend_3d(d['M1'], mirror_z)
    n = extend_3d(d['n'])
    tangent = (M1 - M0) / np.linalg.norm(M1 - M0)
    mirror_length = np.linalg.norm(M1 - M0)
    alpha = d['alpha']
    forward = np.array([np.cos(alpha), np.sin(alpha), 0.0])
    section_axis = np.array([-np.sin(alpha), np.cos(alpha), 0.0])
    if fov_axis == 'horizontal':
        right = section_axis
        up = np.cross(right, forward)
        half_pixels = width / 2
    else:
        up = section_axis
        right = np.cross(forward, up)
        half_pixels = height / 2

    # Inverse ideal lens mapping: radial image coordinate -> ray angle.
    # Preserve the original 2-D FOV along the chosen image axis.
    u, v = np.meshgrid(np.arange(width) + .5, np.arange(height) + .5)
    px = (u - width / 2) * model.edge / half_pixels
    py = (height / 2 - v) * model.edge / half_pixels
    radius = np.hypot(px, py)
    angle, lens_valid = inverse_projection(radius, model.lens)
    scale = np.divide(np.sin(angle), radius, out=np.ones_like(radius), where=radius > 1e-12)
    rays = (np.cos(angle)[..., None] * forward
            + (px * scale)[..., None] * right
            + (py * scale)[..., None] * up)

    def dot(a, b):
        return np.einsum('...i,i->...', a, b)

    def divide(num, den):
        return np.divide(num, den, out=np.full_like(den, np.nan), where=np.abs(den) > 1e-12)

    # Intersect physical camera rays with the finite mirror rectangle.
    eps = 1e-8
    tm = divide(np.dot(M0 - C, n), dot(rays, n))
    Q = C + tm[..., None] * rays
    along = dot(Q - M0, tangent)
    mirror_hit = (lens_valid & (tm > eps) & (along >= -eps)
                  & (along <= mirror_length + eps)
                  & (np.abs(Q[..., 2] - mirror_z) <= mirror_width / 2 + eps))

    # The plane is obtained from the source, not from a hard-coded height.
    x0, x1 = sorted(model.P[:, 0])
    y_plane = float(model.P[0, 1])
    if not np.allclose(model.P[:, 1], y_plane):
        raise ValueError('This renderer requires a horizontal imaging plane.')

    def in_surface(P):
        return ((P[..., 0] >= x0 - eps) & (P[..., 0] <= x1 + eps)
                & (np.abs(P[..., 2]) <= sensor_width / 2 + eps))

    # Direct surface hits can occult mirror rays. They are recorded separately.
    td = divide(y_plane - C[1], rays[..., 1])
    Pd = C + td[..., None] * rays
    # Even the excluded left strip is a physical surface (if left_inset > 0).
    direct_physical = (lens_valid & (td > eps) & (rays[..., 1] < -eps)
                       & (Pd[..., 0] >= -eps) & (Pd[..., 0] <= L + eps)
                       & (np.abs(Pd[..., 2]) <= sensor_width / 2 + eps))
    direct_front = direct_physical & (~mirror_hit | (td < tm - eps))
    direct_hit = direct_front & in_surface(Pd)
    mirror_hit &= ~direct_front

    # Law of reflection. The real camera, rather than the virtual camera,
    # is the ray origin; the virtual-camera result is a consistency check.
    reflected = rays - 2 * dot(rays, n)[..., None] * n
    tp = divide(y_plane - Q[..., 1], reflected[..., 1])
    P = Q + tp[..., None] * reflected
    valid = (mirror_hit & (tp > eps) & (reflected[..., 1] < -eps) & in_surface(P))

    # Diagnostic texture: 2-mm grid, not a prediction of actual fluorescence.
    # Coordinates on the physical surface are sampled, not drawn in image space.
    def texture(points, mask, reflectance=1.0):
        x, z = points[..., 0][mask], points[..., 2][mask]
        kx, kz = np.floor(x / grid_spacing), np.floor((z + sensor_width / 2) / grid_spacing)
        light = ((kx + kz).astype(int) % 2 == 0)
        rgb = np.where(light[:, None], np.array([209, 232, 208]), np.array([91, 152, 111])).astype(float)
        # Grid lines and an asymmetric red orientation mark at x~L/4.
        dx = np.abs((x + grid_spacing / 2) % grid_spacing - grid_spacing / 2)
        dz = np.abs((z + grid_spacing / 2) % grid_spacing - grid_spacing / 2)
        rgb[(dx < .045) | (dz < .045)] = [46, 83, 61]
        mark = ((x - (x0 + .25*(x1-x0)))**2 + (z - sensor_width*.23)**2) < .8**2
        rgb[mark] = [224, 110, 68]
        return np.clip(rgb * reflectance, 0, 255).astype(np.uint8)

    image = np.full((height, width, 3), [17, 21, 26], dtype=np.uint8)
    image[mirror_hit] = [58, 64, 71]     # mirror reflecting unspecified background
    image[valid] = texture(P, valid, .92)
    if show_direct:
        image[direct_hit] = texture(Pd, direct_hit)

    # Quantitative outputs: pixel utilization vs physical surface coverage.
    # Physical coverage uses forward projection of a dense uniform surface
    # grid, not the fraction of unique sampled camera pixels.
    gx, gz = np.meshgrid(np.linspace(x0, x1, 601), np.linspace(-sensor_width/2, sensor_width/2, 401))
    S = np.stack([gx, np.full_like(gx, y_plane), gz], axis=-1)
    Cv = C - 2*np.dot(C-M0, n)*n
    vs = S - Cv
    t = divide(np.dot(M0-Cv, n), dot(vs, n))
    QS = Cv + t[..., None] * vs
    a = dot(QS-M0, tangent)
    aperture = ((t > eps) & (t < 1-eps) & (a >= -eps) & (a <= mirror_length+eps)
                & (np.abs(QS[..., 2]-mirror_z) <= mirror_width/2+eps))
    cr = QS-C
    depth = dot(cr, forward)
    xx, yy = dot(cr, right), dot(cr, up)
    radial = np.hypot(xx, yy)
    ang = np.arctan2(radial, depth)
    rproj = project(np.minimum(ang, np.pi/2-1e-9), model.lens)
    fac = np.divide(rproj, radial, out=np.zeros_like(radial), where=radial>eps)
    ux, uy = xx*fac, yy*fac
    sensor_visible = (aperture & (depth>eps) & (np.abs(ux) <= width/2*model.edge/half_pixels+eps)
                      & (np.abs(uy) <= height/2*model.edge/half_pixels+eps))
    # Check direct occlusion along C -> Q for forward-projected surface points.
    tt = divide(y_plane-C[1], cr[..., 1])
    block = C + tt[..., None]*cr
    occluded = ((tt > eps) & (tt < 1-eps) & (cr[...,1]<-eps)
                & (block[...,0]>=-eps) & (block[...,0]<=L+eps)
                & (np.abs(block[...,2])<=sensor_width/2+eps))
    sensor_visible &= ~occluded

    # Central-section utilization: sample corresponding pixel line.
    centerline = valid[height//2, :] if fov_axis == 'horizontal' else valid[:, width//2]
    # Use trapezoidal quadrature on the physical plane grid for coverage.
    weights = np.ones_like(gx); weights[[0,-1],:] *= .5; weights[:,[0,-1]] *= .5
    coverage = np.sum(weights*sensor_visible)/np.sum(weights)
    stats = dict(image_width=int(width), image_height=int(height), sensor_width_mm=float(sensor_width),
                 mirror_width_mm=float(mirror_width), fov_axis=fov_axis, section_fov_deg=float(np.rad2deg(model.phi)),
                 imaging_plane_y_mm=y_plane, camera_center_3d=C.tolist(), virtual_camera_3d=Cv.tolist(),
                 mirror_start_3d=M0.tolist(), mirror_end_3d=M1.tolist(),
                 mirror_length_mm=float(mirror_length), camera_alpha_deg=float(np.rad2deg(alpha)),
                 mirror_beta_deg=float(np.rad2deg(d['beta'])),
                 original_section_utilization=float(d['eta']), rendered_section_utilization=float(centerline.mean()),
                 reflected_pixel_utilization=float(valid.mean()), mirror_pixel_utilization=float(mirror_hit.mean()),
                 direct_surface_pixel_fraction=float(direct_hit.mean()), physical_surface_coverage=float(coverage),
                 reflected_pixels=int(valid.sum()),
                 degenerate_left_edge=bool(model.left_inset == 0))
    if valid.any():
        ys,xs=np.where(valid)
        stats['reflected_bbox_pixels']=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]
    else:
        stats['reflected_bbox_pixels']=None
    return dict(image=image, valid=valid, mirror_hit=mirror_hit, direct_hit=direct_hit,
                gx=gx, gz=gz, sensor_visible=sensor_visible, stats=stats)


def save_camera_view(sim, output, show=True):
    """Save rotated raw image, aperture mask and annotated verification figure."""
    import json
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    base = str(output.with_suffix(''))
    raw_path = base + '_camera.png'
    mask_path = base + '_mask.png'
    preview_path = base + '_preview.png'
    stats_path = base + '_stats.json'

    mask = np.zeros(sim['valid'].shape, dtype=np.uint8)
    mask[sim['mirror_hit']] = 1
    mask[sim['direct_hit']] = 2
    mask[sim['valid']] = 3
    colors = np.array([[17,21,26],[89,99,111],[211,151,72],[68,170,121]],dtype=np.uint8)

    # Rotate camera-view products 90 degrees clockwise for easier reading.
    image_rot = np.rot90(sim['image'], -1)
    mask_rgb_rot = np.rot90(colors[mask], -1)

    plt.imsave(raw_path, image_rot)
    plt.imsave(mask_path, mask_rgb_rot)
    s = sim['stats']
    with open(stats_path,'w',encoding='utf-8') as f:
        json.dump(s,f,indent=2)

    fig, axes = plt.subplots(1,3,figsize=(14,4.3),gridspec_kw={'width_ratios':[1,1,.95]})
    axes[0].imshow(image_rot)
    axes[0].set_title('Camera view (ideal ray tracing)',fontsize=11)
    axes[1].imshow(mask_rgb_rot)
    axes[1].set_title('Ray classification',fontsize=11)
    for ax in axes[:2]:
        ax.set_xlabel('v (pixel)')
        ax.set_ylabel('u (pixel)')
    axes[1].legend(handles=[Patch(color=colors[i]/255,label=label) for i,label in enumerate(
        ['Other / no hit','Mirror / background','Direct surface','Reflected sensing area'])],
        loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,fontsize=7,frameon=False)
    axes[2].pcolormesh(sim['gx'],sim['gz'],sim['sensor_visible'].astype(int),
                      cmap=ListedColormap(['#e5e7eb','#44aa79']),vmin=0,vmax=1,shading='nearest')
    axes[2].set_aspect('equal')
    axes[2].set_xlabel('x (mm)')
    axes[2].set_ylabel('z (mm)')
    axes[2].set_title(f"Surface coverage: {s['physical_surface_coverage']:.1%}",fontsize=11)
    fig.suptitle(f"{s['image_height']} x {s['image_width']} (rotated) | Section FOV {s['section_fov_deg']:.0f}° ({s['fov_axis']}) | "
                 f"Reflected image area {s['reflected_pixel_utilization']:.1%} | 2-D section {s['original_section_utilization']:.1%}",fontsize=12)
    fig.tight_layout(rect=[0,.07,1,.92])
    fig.savefig(preview_path,dpi=180,bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)

    print('\n[3-D camera-view simulation]')
    print(f"Original 2-D section utilization: {s['original_section_utilization']:.3%}")
    print(f"Rendered centerline utilization: {s['rendered_section_utilization']:.3%}")
    print(f"Reflected image pixel utilization: {s['reflected_pixel_utilization']:.3%}")
    print(f"Physical sensing surface coverage: {s['physical_surface_coverage']:.3%}")
    print(f"Potential direct view pixel fraction: {s['direct_surface_pixel_fraction']:.3%}")
    if s['degenerate_left_edge']:
        print("Coverage is a sampled area estimate; the coincident left edge remains a limiting ray.")
    print(f"Files: {raw_path}, {mask_path}, {preview_path}, {stats_path}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fov',type=float,default=CAMERA_FOV)
    parser.add_argument('--lens',choices=['pinhole','equidistant','equisolid','stereographic','orthographic'],default=LENS_MODEL)
    parser.add_argument('--target',type=float,default=TARGET_UTILIZATION)
    parser.add_argument('--weight',type=float,default=w_fov)
    parser.add_argument('--size-mode', choices=['height_width','area'], default=SIZE_MODE)
    parser.add_argument('--left-inset',type=float,default=LEFT_IMAGING_INSET,help='Exclude this width at the left of the imaging line (mm).')
    parser.add_argument('--output',default=str(Path(__file__).resolve().parent/'tactile_sensor_cad_angle_geometry'),
                        help='Output basename (without extension); relative paths resolve against the script folder.')
    parser.add_argument('--no-show',action='store_true')
    parser.add_argument('--sensor-width',type=float,default=SENSOR_WIDTH)
    parser.add_argument('--mirror-width',type=float,default=MIRROR_WIDTH)
    parser.add_argument('--image-width',type=int,default=IMAGE_WIDTH)
    parser.add_argument('--image-height',type=int,default=IMAGE_HEIGHT)
    parser.add_argument('--fov-axis',choices=['horizontal','vertical'],default=FOV_AXIS)
    parser.add_argument('--camera-z',type=float,default=CAMERA_Z)
    parser.add_argument('--mirror-z',type=float,default=MIRROR_Z)
    parser.add_argument('--grid-spacing',type=float,default=GRID_SPACING)
    parser.add_argument('--show-direct',action='store_true',default=SHOW_DIRECT_VIEW)
    parser.add_argument('--skip-layout-plot',action='store_true')
    args=parser.parse_args()
    out=Path(args.output)
    if not out.is_absolute():
        args.output=str(Path(__file__).resolve().parent/out)
    model=LayoutModel(args.fov,args.lens,args.target,args.weight,args.size_mode,args.left_inset)
    d,r=model.optimize()
    print(f'Converged: {r.success}; objective: {r.fun:.6f}')
    print(f'Projection: {args.lens}; FOV: {args.fov:g} deg')
    print(f'Alpha: {np.rad2deg(d["alpha"]):.3f} deg; beta: {np.rad2deg(d["beta"]):.3f} deg')
    print(f'Perspective angle: {np.rad2deg(d["theta"]):.3f} deg')
    print(f'Required symmetric FOV: {np.rad2deg(2*d["half_fov"]):.3f} deg')
    print(f'Image utilization: {d["eta"]:.3%}; target: {args.target:.1%}')
    print(f'Normalized image endpoints: {d["image_x"]}')
    print(f'Mirror length: {d["Lm"]:.3f} mm; envelope: {d["width"]:.3f} x {d["height"]:.3f} mm')
    print(f'Camera-mirror clearance: {d["d_mirror"]:.3f} mm; camera-elastomer: {d["d_elastomer"]:.3f} mm')
    print(f'Camera optical center C: x_C={d["C"][0]:.3f} mm, y_C={d["C"][1]:.3f} mm (relative to M0)')
    B = d['cam'][2 + int(np.argmin(d['cam'][2:,1]))]
    print(f'CAD datum B (lower rear corner): x_B={B[0]:.3f} mm, y_B={B[1]:.3f} mm (relative to M0)')
    print(f'CAD datum B from elastomer bottom-left: ({B[0]:.3f}, {B[1]+h:.3f}) mm')
    print(f'CAD datum B from elastomer bottom-right: ({B[0]-L:.3f}, {B[1]+h:.3f}) mm')
    print(f'Camera rearward axis inclination (from +x): {np.rad2deg(wrap_angle(d["alpha"]+np.pi)):.3f} deg')
    print(f'CAD mounting angle at B (from leftward horizontal): {abs(np.rad2deg(wrap_angle(d["alpha"]-np.pi))):.3f} deg')
    print(f'Virtual camera center: {d["Cv"]}')
    print(f'Camera-to-optical-region clearance: {d["d_optical"]:.6f} mm (min {OPTICAL_CLEARANCE:g})')
    print(f'Camera lowest y: {d["camera_min_y"]:.6f} mm (min {CAMERA_MIN_Y:g})')
    print(f'Mirror start: {d["M0"]}; left imaging inset: {model.left_inset:g} mm')
    print(f'Size objective: {args.size_mode}')
    print(f'Minimum constraint residual: {np.min(model.constraints(r.x)):.3e}')
    print('All configured geometric constraints satisfied.')
    if model.left_inset == 0:
        print('WARNING: the left endpoint is a degenerate limiting ray; full edge coverage is not physically guaranteed. Left mirror margin is zero.')
    if not args.skip_layout_plot:
        model.plot(d,args.output,not args.no_show)
    sim = simulate_camera(model,d,sensor_width=args.sensor_width,mirror_width=args.mirror_width,
                          width=args.image_width,height=args.image_height,fov_axis=args.fov_axis,
                          camera_z=args.camera_z,mirror_z=args.mirror_z,grid_spacing=args.grid_spacing,
                          show_direct=args.show_direct)
    save_camera_view(sim,args.output,show=not args.no_show)

if __name__=='__main__':
    main()
