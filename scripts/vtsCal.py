"""Paper-inspired rectangular-camera adaptation of Gao et al., IEEE Sensors Journal (2024), Eq. (1a).
Run: python tactile_sensor_paper_optimization.py
Dependencies: numpy scipy matplotlib shapely
Distances in mm; angles in radians internally. Optimizes lambda, mounting angle, mirror angle.
Ideal reference distance is calculated from geometry, not a measured focus distance.
The imaging plane defaults to y=0, matching the supplied source; set OPTICAL_LAYER_Y=-h for the lower face.
No refraction, housing, finite lens pupil, or real focus/illumination simulation.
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
CAMERA_FOV = 65.0  # full FOV in the 2-D section, NOT diagonal FOV
CAMERA_BODY_LENGTH = 5.14
CAMERA_BODY_THICKNESS = 8.56
# Projection: pinhole / equidistant / equisolid / stereographic / orthographic
LENS_MODEL = 'pinhole'
TARGET_UTILIZATION = 0.9  # reference sizing only, not a penalty
IDEAL_IMAGING_DISTANCE = None  # auto; optional measured reference in mm
CAMERA_MIN_FOCUS_DISTANCE = None  # optional approximate minimum axial distance, mm
OPTICAL_LAYER_Y = 0.0  # original source; use -h for bottom imaging surface
LEFT_IMAGING_INSET = 0.0
MIRROR_START = np.array([0.0, 0.0])
MIRROR_MARGIN = 0.0  # strict nominal geometry; can increase for manufacturing
CAMERA_MIN_Y = -h

# ===================== 3-D camera-view configuration =====================
# z is the out-of-section direction. Dimensions below are NOT inferred
# from the 2-D optimization. Set them to the actual hardware dimensions.
SENSOR_WIDTH = 20.0             # mm, transverse dimension of sensing plane
MIRROR_WIDTH = 21.0             # mm, transverse clear mirror aperture
IMAGE_WIDTH = 1280               # pixels
IMAGE_HEIGHT = 720              # pixels
FOV_AXIS = 'vertical'         # orientation of the original x-y section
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


def ideal_distance(length, width, phi, lens, target, image_width, image_height, fov_axis):
    """Geometric reference distance for a centered, parallel target.
    Uses equal pixel pitch and the specified radial projection. Not a focus measurement.
    """
    edge = float(project(phi/2, lens))
    ratio = image_height/image_width if fov_axis == 'horizontal' else image_width/image_height
    angles, valid = inverse_projection(np.array([target*edge, target*edge*ratio]), lens)
    # If the perpendicular axis reaches the model's 90-degree limit, it imposes no tighter distance.
    angles = np.minimum(angles, np.pi/2-1e-9)
    if np.any(angles <= 0):
        raise ValueError('Invalid reference projection angle.')
    dx, dz = np.array([length, width])/(2*np.tan(angles))
    return float(max(dx, dz))


def separation(a, b):
    """Signed separating-axis gap between convex polygons; >=0 means no interior overlap."""
    axes = []
    for p in (a,b):
        e = np.roll(p,-1,axis=0)-p
        lengths = np.linalg.norm(e,axis=1)
        e = e[lengths>1e-10]/lengths[lengths>1e-10,None]
        axes.extend(np.column_stack((-e[:,1],e[:,0])))
    axes = np.asarray(axes)
    aa,bb = a@axes.T,b@axes.T
    return float(np.max(np.maximum(bb.min(axis=0)-aa.max(axis=0),aa.min(axis=0)-bb.max(axis=0))))


class LayoutModel:
    def __init__(self, fov=CAMERA_FOV, lens=LENS_MODEL, target=TARGET_UTILIZATION,
                 left_inset=LEFT_IMAGING_INSET, sensor_width=SENSOR_WIDTH,
                 image_width=IMAGE_WIDTH, image_height=IMAGE_HEIGHT, fov_axis=FOV_AXIS,
                 ideal=IDEAL_IMAGING_DISTANCE, min_focus=CAMERA_MIN_FOCUS_DISTANCE,
                 optical_y=OPTICAL_LAYER_Y):
        if not 0<fov<180 or not 0<target<=1 or not 0<=left_inset<L:
            raise ValueError('Invalid FOV, utilization or inset.')
        if min(L,h,CAMERA_BODY_LENGTH,CAMERA_BODY_THICKNESS,sensor_width,image_width,image_height)<=0:
            raise ValueError('Dimensions must be positive.')
        if not -h<=optical_y<=0 or fov_axis not in ('horizontal','vertical'):
            raise ValueError('Imaging plane must be within the stack; invalid FOV axis.')
        self.left_inset=left_inset
        self.P=np.array([[left_inset,optical_y],[L,optical_y]],float)
        self.O=self.P.mean(axis=0)
        self.elastomer=np.array([[0.,0.],[L,0.],[L,-h],[0.,-h]])
        self.el_poly=Polygon(self.elastomer)
        self.phi=np.deg2rad(fov)
        self.lens,self.target=lens,target
        self.edge=float(project(self.phi/2,lens))
        self.min_focus=min_focus
        if min_focus is not None and (not np.isfinite(min_focus) or min_focus<=0):
            raise ValueError('Minimum focus distance must be positive or None.')
        self.geometric_reference=ideal_distance(L-left_inset,sensor_width,self.phi,lens,target,image_width,image_height,fov_axis)
        ref=self.geometric_reference if ideal is None else float(ideal)
        if not np.isfinite(ref) or ref<=0:
            raise ValueError('Ideal distance must be positive or None.')
        self.ideal_imaging_distance=max(ref,min_focus or 0.)

    def geometry(self,z):
        return self._geometry(tuple(float(v) for v in z))

    @lru_cache(maxsize=2048)
    def _geometry(self,z):
        lam, mounting, beta=z
        # B is the lower rear corner; mounting is positive when front rises to left.
        alpha=np.pi-mounting
        u=np.array([np.cos(alpha),np.sin(alpha)])
        v=np.array([-u[1],u[0]])
        B=np.array([lam,-h])
        C=B+CAMERA_BODY_LENGTH*u-CAMERA_BODY_THICKNESS/2*v
        cam=camera_rectangle(C,alpha)
        M0=MIRROR_START.copy()
        n=np.array([-np.sin(beta),np.cos(beta)])
        tangent=np.array([np.cos(beta),np.sin(beta)])
        q=M0@n
        Cv=C-2*(C@n-q)*n
        s=Cv@n-q
        uv=u-2*(u@n)*n
        gamma=np.arctan2(uv[1],uv[0])
        d=self.O-Cv
        d1=float(d@uv)
        d2=float(np.linalg.norm(d-d1*uv))
        theta=float(np.arccos(np.clip(abs(uv[1]),0,1)))
        rays=self.P-Cv
        den=rays@n
        if s<=1e-9 or np.any(abs(den)<1e-10) or d1<=1e-9:
            return None
        ts=-s/den
        if np.any(ts<=0) or np.any(ts>1+1e-8):
            return None
        Q=Cv+ts[:,None]*rays
        coincident=np.linalg.norm(self.P[0]-M0)<1e-9
        if coincident:
            Q[0]=M0;ts[0]=1.
        if ts[1]>=1 or (not coincident and ts[0]>=1):
            return None
        a,b=(Q-M0)@tangent
        if a < -1e-8 or b<=a+1e-9:
            return None
        M1=Q[1]+MIRROR_MARGIN*tangent
        Lm=b+MIRROR_MARGIN
        delta=wrap_angle(np.arctan2(rays[:,1],rays[:,0])-gamma)
        if np.max(abs(delta))>=np.pi/2-1e-10:
            return None
        image_x=project(delta,self.lens)/self.edge
        eta=abs(image_x[1]-image_x[0])/2
        tc=-s/(d@n)
        Qc=Cv+tc*d
        bundle=np.array([self.P[0],self.P[1],Q[1]]+([] if coincident else [Q[0]]))
        # Reflected bundle must not be blocked by the camera. Camera-to-mirror
        # rays are in the front half-plane; check stack interference on that leg.
        incident=np.array([C,Q[0],Q[1]])
        cam_poly=Polygon(cam)
        optical_region=Polygon(bundle)
        mirror_line=LineString([M0,M1])
        span=np.ptp(np.vstack([self.elastomer,cam,M0,M1]),axis=0)
        # Physical thickness includes the mirror end and camera, not virtual camera.
        t=float(span[1])
        return dict(C=C,Cv=Cv,alpha=alpha,mounting=mounting,lam=lam,beta=beta,theta=theta,
                    n=n,q=q,s=s,Q=Q,Qc=Qc,ts=ts,M0=M0,M1=M1,Lm=Lm,cam=cam,
                    width=float(span[0]),height=t,t=t,d1=d1,d2=d2,D=float(np.linalg.norm(d)),
                    half_fov=float(np.max(abs(delta))),delta=delta,image_x=image_x,eta=float(eta),
                    d_mirror=cam_poly.distance(mirror_line),d_elastomer=cam_poly.distance(self.el_poly),
                    d_optical=cam_poly.distance(optical_region),camera_min_y=float(cam[:,1].min()),
                    mirror_side=float(np.min(q-cam@n)),stack_sep=separation(cam,self.elastomer),
                    optical_sep=separation(cam,bundle),incident_sep=separation(incident,self.elastomer),
                    focus_depth=float(np.min(rays@uv)),coincident=coincident,uv=uv)

    def objective(self,z):
        d=self.geometry(z)
        if d is None: return 1e12
        return d['t']**2+d['d2']**2+(L*(np.cos(d['theta'])*self.ideal_imaging_distance/d['d1']-1))**2

    def constraints(self,z):
        d=self.geometry(z)
        if d is None: return np.full(12,-1e6)
        # Paper constraints expressed for a rectangular housing, with no extra
        # engineering clearances. Numerical tolerance permits boundary contact.
        return np.array([d['mirror_side'],d['camera_min_y']+h,
                         self.phi/2-d['half_fov'],d['stack_sep'],d['optical_sep'],
                         d['incident_sep'],d['d1']-1e-8,d['t']-1e-8,
                         d['theta']-1e-8,np.pi/2-d['theta']-1e-8,
                         min(d['M0'][1],d['M1'][1]),
                         d['focus_depth']-self.min_focus if self.min_focus is not None else 1.])

    def optimize(self):
        bounds=[(L,3*L+CAMERA_BODY_LENGTH),(0.,np.deg2rad(89.)),(np.deg2rad(.1),np.deg2rad(89.))]
        # Equality of the bottom corner is imposed by construction. Tiny numerical
        # tolerance avoids rejecting round-off at exact tangencies.
        con=NonlinearConstraint(self.constraints,-1e-9,np.inf)
        result=differential_evolution(self.objective,bounds,constraints=(con,),seed=42,
                    popsize=20,maxiter=600,tol=1e-9,polish=False)
        best=self.geometry(result.x)
        if best is None or np.min(self.constraints(result.x)) < -1e-7:
            raise RuntimeError('No feasible layout found. Check geometry and focus limit.')
        if not result.success: print('Warning: best feasible candidate; convergence not established.')
        return best,result

    def plot(self, d, output, show=True):
        fig, ax = plt.subplots(figsize=(10, 6.5))
        C, Cv, M0, M1 = d['C'], d['Cv'], d['M0'], d['M1']
        alpha, beta, n = d['alpha'], d['beta'], d['n']
        ax.add_patch(MplPolygon(self.elastomer, facecolor='#c6e1ef', edgecolor='#367b9e', lw=1.5))
        # Light fill identifies the forbidden optical bundle without extra labels.
        ax.add_patch(MplPolygon([self.P[0], self.P[1], d['Q'][1]] + ([d['Q'][0]] if not d['coincident'] else []),
                                facecolor='#f2b75d', edgecolor='none', alpha=.14, zorder=0))
        ax.text(L/2, -h/2, 'Elastomer', ha='center', va='center', color='#205f80')
        for P, Q in zip(self.P, d['Q']):
            ax.plot(*np.array([Cv, Q]).T, '--', color='#999999', lw=1)
            ax.plot(*np.array([C,Q,P]).T, color='#d97706', lw=1.5)
        ax.plot(*np.array([C,d['Qc'],self.O]).T, color='#b42318', lw=1.6)
        # Actual optical axis is independent of the ray to the target center.
        u=np.array([np.cos(alpha),np.sin(alpha)])
        ax.plot(*np.array([C,C+4*u]).T, '--', color='#367b9e', lw=1.1, label='Optical axis')
        ax.plot(self.P[:,0],self.P[:,1],color='#367b9e',lw=2.2,zorder=3)
        ax.legend(loc='upper right',fontsize=8,frameon=False)
        ax.text(L/2,self.P[0,1]+(.25 if self.P[0,1]>=0 else -.35),
                f'Imaging plane: y = {self.P[0,1]:g} mm',ha='center',fontsize=8,color='#205f80')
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
        ax.set_title(f'Paper objective | {self.lens} | Image utilization: {d["eta"]:.1%}',fontsize=12)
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
                 degenerate_left_edge=bool(d['coincident']))
    if valid.any():
        ys,xs=np.where(valid)
        stats['reflected_bbox_pixels']=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]
    else:
        stats['reflected_bbox_pixels']=None
    return dict(image=image, valid=valid, mirror_hit=mirror_hit, direct_hit=direct_hit,
                gx=gx, gz=gz, sensor_visible=sensor_visible, stats=stats)


def save_camera_view(sim, output, show=True):
    """Save raw image, aperture mask and annotated verification figure.

    The two camera-view panels are rotated 90 degrees clockwise only for the
    horizontal FOV axis; the vertical axis keeps its native orientation.
    """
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

    s = sim['stats']
    # Camera-view panels are re-oriented per FOV axis: 90 deg clockwise for the
    # horizontal axis, 180 deg for the vertical axis.
    if s['fov_axis'] == 'horizontal':
        k, rotation_deg = -1, 90
    else:
        k, rotation_deg = 2, 180
    image_rot = np.rot90(sim['image'], k)
    mask_rgb_rot = np.rot90(colors[mask], k)

    plt.imsave(raw_path, image_rot)
    plt.imsave(mask_path, mask_rgb_rot)
    s.update(saved_image_width=int(image_rot.shape[1]), saved_image_height=int(image_rot.shape[0]), rotation_clockwise_deg=rotation_deg)
    rr,cc=np.where(np.rot90(sim['valid'],k))
    s['saved_reflected_bbox_pixels']=[int(cc.min()),int(rr.min()),int(cc.max()),int(rr.max())] if cc.size else None
    with open(stats_path,'w',encoding='utf-8') as f:
        json.dump(s,f,indent=2)

    col_label = 'Rotated column (pixel)'
    row_label = 'Rotated row (pixel)'
    fig, axes = plt.subplots(1,3,figsize=(14,4.3),gridspec_kw={'width_ratios':[1,1,.95]})
    axes[0].imshow(image_rot)
    axes[0].set_title('Camera view (ideal ray tracing)',fontsize=11)
    axes[1].imshow(mask_rgb_rot)
    axes[1].set_title('Ray classification',fontsize=11)
    for ax in axes[:2]:
        ax.set_xlabel(col_label)
        ax.set_ylabel(row_label)
    fig.legend(handles=[Patch(color=colors[i]/255,label=label) for i,label in enumerate(
        ['Other / no hit','Mirror / background','Direct surface','Reflected sensing area'])],
        loc='lower center',bbox_to_anchor=(.5,.01),ncol=4,fontsize=8,frameon=False)
    axes[2].pcolormesh(sim['gx'],sim['gz'],sim['sensor_visible'].astype(int),
                      cmap=ListedColormap(['#e5e7eb','#44aa79']),vmin=0,vmax=1,shading='nearest')
    axes[2].set_aspect('equal')
    axes[2].set_xlabel('x (mm)')
    axes[2].set_ylabel('z (mm)')
    axes[2].set_title(f"Surface coverage: {s['physical_surface_coverage']:.1%}",fontsize=11)
    fig.suptitle(f"{s['saved_image_height']} x {s['saved_image_width']} (rotated {rotation_deg}°) | Section FOV {s['section_fov_deg']:.0f}° ({s['fov_axis']}) | "
                 f"Reflected image area {s['reflected_pixel_utilization']:.1%} | 2-D section {s['original_section_utilization']:.1%}",fontsize=12)
    fig.tight_layout(rect=[0,.16,1,.92])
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
    parser.add_argument('--ideal-distance',type=float,default=IDEAL_IMAGING_DISTANCE)
    parser.add_argument('--min-focus',type=float,default=CAMERA_MIN_FOCUS_DISTANCE)
    parser.add_argument('--optical-y',type=float,default=OPTICAL_LAYER_Y)
    parser.add_argument('--left-inset',type=float,default=LEFT_IMAGING_INSET,help='Exclude this width at the left of the imaging line (mm).')
    parser.add_argument('--output',default=str(Path(__file__).resolve().parent/'tactile_sensor_paper_geometry'),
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
    parser.add_argument('--show-direct',dest='show_direct',action='store_true',default=SHOW_DIRECT_VIEW)
    parser.add_argument('--no-show-direct',dest='show_direct',action='store_false')
    parser.add_argument('--skip-layout-plot',action='store_true')
    args=parser.parse_args()
    out=Path(args.output)
    if not out.is_absolute():
        args.output=str(Path(__file__).resolve().parent/out)
    model=LayoutModel(args.fov,args.lens,args.target,args.left_inset,args.sensor_width,
                      args.image_width,args.image_height,args.fov_axis,args.ideal_distance,args.min_focus,args.optical_y)
    d,r=model.optimize()
    print(f'Converged: {r.success}; paper objective J: {r.fun:.6f} mm^2; sqrt(J): {np.sqrt(r.fun):.6f} mm')
    print(f'Geometric reference: {model.geometric_reference:.6f} mm; used dbar1: {model.ideal_imaging_distance:.6f} mm')
    print(f't={d["t"]:.6f}, d1={d["d1"]:.6f}, d2={d["d2"]:.6f} mm')
    print(f'Objective terms: {d["t"]**2:.6f}, {d["d2"]**2:.6f}, {(L*(np.cos(d["theta"])*model.ideal_imaging_distance/d["d1"]-1))**2:.6f}')
    print(f'Projection: {args.lens}; FOV: {args.fov:g} deg')
    print(f'Alpha: {np.rad2deg(d["alpha"]):.3f} deg; beta: {np.rad2deg(d["beta"]):.3f} deg')
    print(f'Perspective angle: {np.rad2deg(d["theta"]):.3f} deg')
    print(f'Required symmetric FOV: {np.rad2deg(2*d["half_fov"]):.3f} deg')
    print(f'Image utilization: {d["eta"]:.3%}; reference sizing utilization: {args.target:.1%} (not a hard target)')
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
    print(f'Camera-to-optical-region clearance: {d["d_optical"]:.6f} mm (boundary contact permitted)')
    print(f'Camera lowest y: {d["camera_min_y"]:.6f} mm (min {CAMERA_MIN_Y:g})')
    print(f'Mirror start: {d["M0"]}; left imaging inset: {model.left_inset:g} mm')
    print(f'Minimum constraint residual: {np.min(model.constraints(r.x)):.3e}')
    print('All configured geometric constraints satisfied.')
    if d['coincident']:
        print('WARNING: the left endpoint is a degenerate limiting ray; full edge coverage is not physically guaranteed. Left mirror margin is zero.')
    if not args.skip_layout_plot:
        model.plot(d,args.output,not args.no_show)
    sim = simulate_camera(model,d,sensor_width=args.sensor_width,mirror_width=args.mirror_width,
                          width=args.image_width,height=args.image_height,fov_axis=args.fov_axis,
                          camera_z=args.camera_z,mirror_z=args.mirror_z,grid_spacing=args.grid_spacing,
                          show_direct=args.show_direct)
    sim['stats'].update(paper_objective=float(r.fun), objective_converged=bool(r.success),
        lambda_mm=float(d['lam']), mounting_angle_deg=float(np.rad2deg(d['mounting'])),
        theta_deg=float(np.rad2deg(d['theta'])), thickness_mm=d['t'], envelope_width_mm=d['width'],
        d1_mm=d['d1'],d2_mm=d['d2'],ideal_distance_mm=model.ideal_imaging_distance,
        constraint_residuals=model.constraints(r.x).tolist())
    save_camera_view(sim,args.output,show=not args.no_show)

if __name__=='__main__':
    main()
