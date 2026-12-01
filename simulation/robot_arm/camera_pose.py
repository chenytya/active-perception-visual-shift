"""Six named views -> camera and end-effector target poses (CPU only, NumPy).

The view geometry is the existing one from :mod:`simulation.camera_views`: the
camera sits at ``center + radius * offset(view)`` and looks at the object
center. Start yaw rotates every offset about world +Z, exactly as
``IsaacYcbEnvironment.camera_position`` does.

Conventions
-----------
* World is Z-up, meters. Quaternions are ``(w, x, y, z)``.
* ``usd`` camera frame: looks along -Z, image up is +Y (USD/OpenGL; what
  ``isaacsim`` RtxCamera poses and ``look_at_quaternion`` use).
* ``optical`` camera frame: looks along +Z, +X image right, +Y image down
  (ROS/OpenCV; the ``camera_color_optical_frame`` of the Franka URDF).
  ``R_optical = R_usd @ USD_TO_OPTICAL``.
* Side views use the Isaac look-at rule with world-up +Z. TOP uses the yaw-only
  orientation of the offline view bank (``capture_view``): looking straight down
  with image up = world +Y rotated by the start yaw. At yaw 0 this equals
  Isaac's look-at fallback (identity).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from simulation.camera_views import VIEW_IDS, CameraViewPlanner


USD_TO_OPTICAL = np.diag([1.0, -1.0, -1.0])


# --------------------------------------------------------------------------- SO(3)/SE(3) helpers

def rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw: ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def make_transform(rotation=None, translation=None) -> np.ndarray:
    transform = np.eye(4)
    if rotation is not None:
        transform[:3, :3] = np.asarray(rotation, dtype=float)
    if translation is not None:
        transform[:3, 3] = np.asarray(translation, dtype=float)
    return transform


def urdf_origin(xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)) -> np.ndarray:
    return make_transform(rpy_matrix(*rpy), xyz)


def invert_transform(transform: np.ndarray) -> np.ndarray:
    rotation = transform[:3, :3]
    inverse = np.eye(4)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ transform[:3, 3]
    return inverse


def quat_wxyz_from_matrix(rotation: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) with w >= 0 from a rotation matrix."""
    m = np.asarray(rotation, dtype=float)
    trace = np.trace(m)
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    q /= np.linalg.norm(q)
    return -q if q[0] < 0.0 else q


def matrix_from_quat_wxyz(quaternion) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion, dtype=float) / np.linalg.norm(quaternion)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rotation_log(rotation: np.ndarray) -> np.ndarray:
    """Axis-angle vector of a rotation matrix (robust near 0 and pi)."""
    cos_angle = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    angle = math.acos(cos_angle)
    if angle < 1e-9:
        return 0.5 * np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
    if math.pi - angle < 1e-6:
        diagonal = np.clip((np.diag(rotation) + 1.0) / 2.0, 0.0, None)
        axis = np.sqrt(diagonal)
        index = int(np.argmax(axis))
        for j in range(3):
            if j != index:
                axis[j] = math.copysign(axis[j], rotation[index, j] + rotation[j, index])
        return angle * axis / np.linalg.norm(axis)
    axis = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
    return angle * axis / (2.0 * math.sin(angle))


def rotation_distance_deg(rotation_a: np.ndarray, rotation_b: np.ndarray) -> float:
    return math.degrees(np.linalg.norm(rotation_log(np.asarray(rotation_a).T @ np.asarray(rotation_b))))


def pose_error(actual: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """(position error in meters, orientation error in degrees) between 4x4 poses."""
    position = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
    return position, rotation_distance_deg(actual[:3, :3], target[:3, :3])


# --------------------------------------------------------------------------- camera orientation

def look_at_rotation_usd(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """NumPy port of ``isaacsim.core.experimental.utils.transform.look_at_quaternion``.

    Columns are the camera x (right), y (up) and z (backward) axes in world.
    If the view direction is nearly parallel to ``up`` the rule falls back to +Y up.
    """
    forward = np.asarray(target, dtype=float) - np.asarray(eye, dtype=float)
    norm = np.linalg.norm(forward)
    if norm < 1e-12:
        raise ValueError("eye and target coincide")
    forward /= norm
    up = np.asarray(up, dtype=float)
    if abs(float(forward @ up)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    backward = -forward
    right = np.cross(up, backward)
    right /= np.linalg.norm(right)
    camera_up = np.cross(backward, right)
    camera_up /= np.linalg.norm(camera_up)
    return np.column_stack((right, camera_up, backward))


def view_camera_rotation_usd(view_id: str, eye, center, start_yaw_degrees: float = 0.0) -> np.ndarray:
    if view_id == "TOP":
        return rot_z(math.radians(start_yaw_degrees))
    return look_at_rotation_usd(eye, center)


def view_camera_position(view_id: str, center, radius: float, start_yaw_degrees: float = 0.0) -> np.ndarray:
    """Reuse ``CameraViewPlanner.view_position`` and the environment's yaw rotation."""
    center = np.asarray(center, dtype=float)
    position = np.asarray(CameraViewPlanner.view_position(view_id, tuple(center), radius))
    offset = position - center
    return center + rot_z(math.radians(start_yaw_degrees)) @ offset


# --------------------------------------------------------------------------- eye-in-hand mount

def realsense_mount_hand_to_optical() -> np.ndarray:
    """``panda_hand`` -> ``camera_color_optical_frame`` from the cuMotion Franka URDF.

    Chain (Isaac Sim 6.1, isaacsim.robot_motion.cumotion/robot_configurations/franka/robot.urdf):
    camera_joint -> camera_link_joint -> camera_depth_joint -> camera_color_joint
    -> camera_color_optical_joint. The optical axis is parallel to the hand approach (+Z).
    """
    chain = (
        urdf_origin((0.0358116, 0.0, 0.0360562), (0.0, -math.pi / 2, math.pi)),
        urdf_origin((0.0, 0.02, 0.0115)),
        urdf_origin(),
        urdf_origin((0.0, 0.015, 0.0)),
        urdf_origin(rpy=(-math.pi / 2, 0.0, -math.pi / 2)),
    )
    transform = np.eye(4)
    for link in chain:
        transform = transform @ link
    return transform


def tilted_mount_hand_to_optical(tilt_degrees: float, position_hand=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Optical axis tilted from the hand approach (+Z) toward hand +X by ``tilt_degrees``.

    Image right (optical +X) stays along hand +Y, as in the RealSense mount, so
    0 deg reproduces its orientation and 90 deg looks out of the hand's +X side.
    """
    tilt = math.radians(tilt_degrees)
    z_axis = np.array([math.sin(tilt), 0.0, math.cos(tilt)])
    x_axis = np.array([0.0, 1.0, 0.0])
    y_axis = np.cross(z_axis, x_axis)
    return make_transform(np.column_stack((x_axis, y_axis, z_axis)), position_hand)


@dataclass(frozen=True)
class CameraMount:
    """Rigid ``panda_hand`` -> camera transform (optical convention)."""

    hand_to_optical: np.ndarray = field(default_factory=realsense_mount_hand_to_optical)
    name: str = "cumotion_franka_realsense_color_optical"

    @classmethod
    def tilted(cls, tilt_degrees: float, position_hand, name: str | None = None) -> "CameraMount":
        return cls(tilted_mount_hand_to_optical(tilt_degrees, position_hand),
                   name or f"tilted_{tilt_degrees:g}deg_at_{'_'.join(f'{v:g}' for v in position_hand)}")

    @property
    def hand_to_usd(self) -> np.ndarray:
        """Same mount for a USD-convention camera prim (-Z forward, +Y up)."""
        transform = self.hand_to_optical.copy()
        transform[:3, :3] = transform[:3, :3] @ USD_TO_OPTICAL
        return transform

    def hand_pose_from_camera(self, camera_optical_pose: np.ndarray) -> np.ndarray:
        return camera_optical_pose @ invert_transform(self.hand_to_optical)

    def camera_pose_from_hand(self, hand_pose: np.ndarray) -> np.ndarray:
        return hand_pose @ self.hand_to_optical


# --------------------------------------------------------------------------- view targets

@dataclass(frozen=True)
class ViewTarget:
    view_id: str
    camera_position: np.ndarray        # world, m
    camera_rotation_usd: np.ndarray    # world, USD camera convention
    camera_pose_optical: np.ndarray    # world 4x4, optical convention
    hand_pose_world: np.ndarray        # world 4x4 panda_hand target
    hand_pose_base: np.ndarray         # robot-base 4x4 panda_hand target

    @property
    def camera_quaternion_usd_wxyz(self) -> np.ndarray:
        return quat_wxyz_from_matrix(self.camera_rotation_usd)

    def as_dict(self) -> dict:
        return {
            "view_id": self.view_id,
            "camera_position_world_m": self.camera_position.tolist(),
            "camera_orientation_usd_wxyz": self.camera_quaternion_usd_wxyz.tolist(),
            "camera_pose_optical_world": self.camera_pose_optical.tolist(),
            "hand_pose_world": self.hand_pose_world.tolist(),
            "hand_pose_base": self.hand_pose_base.tolist(),
        }


def build_view_targets(
    center,
    radius: float,
    *,
    start_yaw_degrees: float = 0.0,
    mount: CameraMount | None = None,
    world_to_base: np.ndarray | None = None,
    view_ids=VIEW_IDS,
) -> dict[str, ViewTarget]:
    """Camera and hand targets for every named view.

    ``world_to_base`` is the robot base pose in the world (T_world_base).
    """
    mount = mount or CameraMount()
    base_pose = np.eye(4) if world_to_base is None else np.asarray(world_to_base, dtype=float)
    base_inverse = invert_transform(base_pose)
    targets = {}
    for view_id in view_ids:
        eye = view_camera_position(view_id, center, radius, start_yaw_degrees)
        rotation_usd = view_camera_rotation_usd(view_id, eye, center, start_yaw_degrees)
        camera_optical = make_transform(rotation_usd @ USD_TO_OPTICAL, eye)
        hand_world = mount.hand_pose_from_camera(camera_optical)
        targets[view_id] = ViewTarget(
            view_id=view_id,
            camera_position=eye,
            camera_rotation_usd=rotation_usd,
            camera_pose_optical=camera_optical,
            hand_pose_world=hand_world,
            hand_pose_base=base_inverse @ hand_world,
        )
    return targets


# --------------------------------------------------------------------------- projection (overlays, checks)

def project_points_usd_camera(points, camera_position, camera_rotation_usd, *, focal_length_mm: float,
                              horizontal_aperture_mm: float, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Pinhole projection of world points into a USD-convention camera (looks along -Z, +Y up).

    Returns pixel coordinates (N, 2), with the origin at the top-left corner, and the depth of each
    point along the viewing direction (positive in front of the camera). Pixels are square: the
    focal length in pixels is ``width * focal_length / horizontal_aperture``.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    local = (points - np.asarray(camera_position, dtype=float)) @ np.asarray(camera_rotation_usd, dtype=float)
    depth = -local[:, 2]
    focal_px = width * focal_length_mm / horizontal_aperture_mm
    safe = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
    pixels = np.column_stack((width / 2.0 + focal_px * local[:, 0] / safe, height / 2.0 - focal_px * local[:, 1] / safe))
    return pixels, depth
