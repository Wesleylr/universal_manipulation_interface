#!/usr/bin/env python3
"""Unified controller for the arm and gripper demos."""

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np


DEFAULT_ARM_IP = "192.168.1.18"
DEFAULT_ARM_PORT = 8080
DEFAULT_ARM_DELTA_POSE = [0.0, 0.0, 0.0, 0.2, 0.0, 0.0]
DEFAULT_ARM_SPEED = 5
DEFAULT_ARM_CONNECT_RETRIES = 10
DEFAULT_ARM_CONNECT_RETRY_DELAY_SEC = 1.0

DEFAULT_GRIPPER_PORT = "/dev/ttyUSB60"
DEFAULT_GRIPPER_DISTANCE_M = 0.09
DEFAULT_CAMERA_WIDTH = 640
DEFAULT_CAMERA_HEIGHT = 480
DEFAULT_CAMERA_FPS = 30
DEFAULT_FISHEYE_CAMERA_INDEX = 0
DEFAULT_REALSENSE_SERIAL_NUMBER = None
DEFAULT_CAMERA_OUTPUT_DIR = Path("gripper_camera_output")
DEFAULT_PIKA_SDK_ROOT = Path("/home/ubuntu/Documents/CodeField/zehao/pika_sdk")

GRIPPER_OFFSET_MID_MM = 4.0
GRIPPER_OFFSET_LOW_MM = 8.0


def _matrix_to_numpy(matrix):
    return np.asarray(matrix.data, dtype=np.float32).reshape(4, 4)


class PikaRobot:
    """A small wrapper that can control the arm and gripper independently."""

    def __init__(
        self,
        arm_ip=DEFAULT_ARM_IP,
        arm_port=DEFAULT_ARM_PORT,
        gripper_port=DEFAULT_GRIPPER_PORT,
        camera_width=DEFAULT_CAMERA_WIDTH,
        camera_height=DEFAULT_CAMERA_HEIGHT,
        camera_fps=DEFAULT_CAMERA_FPS,
        fisheye_camera_index=DEFAULT_FISHEYE_CAMERA_INDEX,
        realsense_serial_number=DEFAULT_REALSENSE_SERIAL_NUMBER,
        pika_sdk_root=DEFAULT_PIKA_SDK_ROOT,
        arm_delta_pose=None,
        arm_pose=None,
        arm_speed=DEFAULT_ARM_SPEED,
        arm_connect_retries=DEFAULT_ARM_CONNECT_RETRIES,
        arm_connect_retry_delay_sec=DEFAULT_ARM_CONNECT_RETRY_DELAY_SEC,
        gripper_distance_m=DEFAULT_GRIPPER_DISTANCE_M,
    ):
        self.arm_ip = arm_ip
        self.arm_port = arm_port
        self.gripper_port = gripper_port
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.camera_fps = camera_fps
        self.fisheye_camera_index = fisheye_camera_index
        self.realsense_serial_number = realsense_serial_number
        self.pika_sdk_root = Path(pika_sdk_root) if pika_sdk_root is not None else None
        if arm_delta_pose is None and arm_pose is not None:
            arm_delta_pose = arm_pose
        self.arm_delta_pose = list(arm_delta_pose) if arm_delta_pose is not None else list(DEFAULT_ARM_DELTA_POSE)
        self.arm_speed = int(arm_speed)
        self.arm_connect_retries = int(arm_connect_retries)
        self.arm_connect_retry_delay_sec = float(arm_connect_retry_delay_sec)
        self.gripper_distance_m = gripper_distance_m

        self._arm = None
        self._arm_handle = None
        self._gripper = None
        self._gripper_enabled = False
        self._fisheye_camera = None
        self._realsense_camera = None
        self._fisheye_camera_info = {}
        self._realsense_camera_info = {}
        self._camera_config = None

    @property
    def arm_ready(self):
        return self._arm is not None

    @property
    def gripper_ready(self):
        return self._gripper is not None

    @property
    def cameras_ready(self):
        return self._camera_connected(self._fisheye_camera) and self._camera_connected(self._realsense_camera)

    @staticmethod
    def _normalize_pose(pose):
        if pose is None:
            return None

        pose_list = list(pose)
        if len(pose_list) != 6:
            raise ValueError("Pose must contain exactly 6 values: x, y, z, rx, ry, rz")
        return pose_list

    def connect_arm(self):
        if self._arm is not None:
            return self._arm

        rm_robot_interface = importlib.import_module("Robotic_Arm.rm_robot_interface")
        RoboticArm = rm_robot_interface.RoboticArm
        rm_thread_mode_e = rm_robot_interface.rm_thread_mode_e

        attempts = max(1, self.arm_connect_retries)
        last_error = None
        for attempt in range(1, attempts + 1):
            arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
            handle = None
            try:
                handle = arm.rm_create_robot_arm(self.arm_ip, self.arm_port)
                if handle is not None and getattr(handle, "id", -1) >= 0:
                    self._arm = arm
                    self._arm_handle = handle
                    print(f"Arm handle id: {handle.id}")
                    return arm
                last_error = f"invalid handle: {handle}"
            except Exception as exc:
                last_error = exc

            try:
                arm.rm_delete_robot_arm()
            except Exception:
                pass

            if attempt < attempts:
                print(
                    f"Arm connection attempt {attempt}/{attempts} failed "
                    f"for {self.arm_ip}:{self.arm_port}: {last_error}. Retrying..."
                )
                time.sleep(self.arm_connect_retry_delay_sec)

        raise RuntimeError(
            f"Failed to connect to robot arm at {self.arm_ip}:{self.arm_port} "
            f"after {attempts} attempts. Last error: {last_error}"
        )

    def _require_arm(self):
        if self._arm is None:
            raise RuntimeError("Arm is not connected. Call start(connect_arm=True) before arm operations.")
        return self._arm

    @staticmethod
    def _make_rm_matrix(matrix):
        rm_robot_interface = importlib.import_module("Robotic_Arm.rm_robot_interface")
        return rm_robot_interface.rm_matrix_t(data=np.asarray(matrix, dtype=np.float32).tolist())

    def arm_pose_to_matrix(self, pose):
        """Convert a RealMan TCP pose to a 4x4 matrix using the RealMan SDK."""
        arm = self._require_arm()
        pose = self._normalize_pose(pose)
        return _matrix_to_numpy(arm.rm_algo_pos2matrix(list(map(float, pose))))

    def arm_matrix_to_pose(self, matrix):
        """Convert a 4x4 matrix to a RealMan TCP pose using the RealMan SDK."""
        arm = self._require_arm()
        rm_matrix = self._make_rm_matrix(matrix)
        pose = arm.rm_algo_matrix2pos(rm_matrix, 1)
        return np.asarray(self._normalize_pose(pose), dtype=np.float32)

    def apply_arm_delta_pose(self, current_pose, delta_pose):
        """Apply a TCP delta pose with RealMan's native rm_algo_pose_move."""
        arm = self._require_arm()
        current_pose = self._normalize_pose(current_pose)
        delta_pose = np.asarray(self._normalize_pose(delta_pose), dtype=np.float32).copy()
        # RealMan returns TCP poses in radians, but rm_algo_pose_move expects
        # delta rotations in degrees.
        delta_pose[3:] = np.rad2deg(delta_pose[3:])
        target_pose = arm.rm_algo_pose_move(
            list(map(float, current_pose)),
            list(map(float, delta_pose)),
            1,
        )
        return np.asarray(self._normalize_pose(target_pose), dtype=np.float32)

    def start(
        self,
        connect_arm=False,
        connect_gripper=True,
        connect_cameras=True,
        enable_gripper=False,
        camera_warmup_frames=10,
        fisheye_timeout=5.0,
    ):
        """Initialize hardware once before an eval/control loop.

        After start(), observation calls only read frames and action calls reuse
        existing arm/gripper connections.
        """
        if connect_arm:
            self.connect_arm()
        if connect_gripper or enable_gripper or connect_cameras:
            self.connect_gripper()
        if enable_gripper:
            self.enable_gripper()
        if connect_cameras:
            self.start_cameras(
                camera_warmup_frames=camera_warmup_frames,
                fisheye_timeout=fisheye_timeout,
            )
        return self

    def get_current_arm_pose(self, verbose=True):
        arm = self._require_arm()
        last_ret_code = None
        last_state = None
        for attempt in range(3):
            ret_code, stat_dict = arm.rm_get_current_arm_state()
            last_ret_code = ret_code
            last_state = stat_dict
            if ret_code == 0 and stat_dict and "pose" in stat_dict:
                break
            time.sleep(0.1 * (attempt + 1))
        else:
            raise RuntimeError(f"Failed to read current arm pose, ret_code={last_ret_code}, state={last_state}")

        current_pose = self._normalize_pose(stat_dict["pose"])
        if verbose:
            print(f"Current arm pose: {current_pose}")
        return current_pose

    def move_arm(self, delta_pose=None, speed=None, block=True):
        delta_pose = self._normalize_pose(delta_pose) if delta_pose is not None else list(self.arm_delta_pose)
        speed = self.arm_speed if speed is None else int(speed)
        block_flag = 1 if block else 0

        arm = self._require_arm()
        current_pose = self.get_current_arm_pose()
        target_pose = [current + delta for current, delta in zip(current_pose, delta_pose)]
        print(f"Relative delta pose: {delta_pose}")
        print(f"Target arm pose: {target_pose}")
        print(f"Move block: {block_flag}")

        result = arm.rm_movel(target_pose, speed, 0, 0, block_flag)
        print(result)
        return result

    def move_arm_to_pose(self, target_pose, speed=None, block=True):
        target_pose = self._normalize_pose(target_pose)
        speed = self.arm_speed if speed is None else int(speed)
        block_flag = 1 if block else 0

        arm = self._require_arm()
        print(f"Target arm pose: {target_pose}")
        print(f"Move block: {block_flag}")
        result = arm.rm_movel(target_pose, speed, 0, 0, block_flag)
        print(result)
        return result

    def follow_arm_to_pose(self, target_pose, verbose=True):
        """Send a Cartesian follow target with RealMan's rm_movep_follow API."""
        target_pose = self._normalize_pose(target_pose)
        arm = self._require_arm()
        if verbose:
            print(f"Follow target arm pose: {target_pose}")
        result = arm.rm_movep_follow(target_pose)
        if verbose:
            print(result)
        return result

    def stream_arm_to_pose(self, target_pose, verbose=True):
        """Stream a Cartesian target with RealMan's CAN-FD follow API."""
        target_pose = self._normalize_pose(target_pose)
        arm = self._require_arm()
        if verbose:
            print(f"CAN-FD target arm pose: {target_pose}")
        result = arm.rm_movep_canfd(
            target_pose,
            follow=True,
            trajectory_mode=0,
            radio=0,
        )
        if verbose:
            print(result)
        return result

    def disconnect_arm(self):
        if self._arm is None:
            return

        try:
            self._arm.rm_delete_robot_arm()
        except Exception as exc:
            print(f"Warning: arm cleanup failed: {exc}")
        finally:
            self._arm = None
            self._arm_handle = None

    def connect_gripper(self):
        if self._gripper is not None:
            return self._gripper

        if self.pika_sdk_root is not None and self.pika_sdk_root.exists():
            sys.path.insert(0, str(self.pika_sdk_root))

        pika_module = importlib.import_module("pika")
        gripper_factory = pika_module.gripper

        controller = gripper_factory(port=self.gripper_port)
        if not controller.connect():
            raise RuntimeError(f"Failed to connect to gripper on {self.gripper_port}")

        self._gripper = controller
        self._gripper_enabled = False
        print(f"Connected to gripper on {self.gripper_port}")
        return controller

    @staticmethod
    def _camera_shape(frame):
        return getattr(frame, "shape", None)

    @staticmethod
    def _json_safe(value):
        if isinstance(value, dict):
            return {str(key): PikaRobot._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [PikaRobot._json_safe(item) for item in value]
        if isinstance(value, np.generic):
            return value.item()
        return value

    @staticmethod
    def _write_image(path, image, label):
        if image is None:
            raise RuntimeError(f"{label} image is empty")
        if not cv2.imwrite(str(path), image):
            raise RuntimeError(f"Failed to write {label} image: {path}")
        print(f"{label}: {Path(path).resolve()}")

    @staticmethod
    def detect_realsense_serial():
        try:
            import pyrealsense2 as rs
        except ImportError:
            return None

        try:
            devices = rs.context().query_devices()
            if len(devices) == 0:
                return None
            return devices[0].get_info(rs.camera_info.serial_number)
        except Exception:
            return None

    @staticmethod
    def _wait_for_fisheye_frame(camera, timeout_sec):
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            success, frame = camera.get_frame()
            if success and frame is not None:
                return frame
            time.sleep(0.05)
        return None

    @staticmethod
    def _warmup_realsense(camera, frame_count):
        color_frame = None
        depth_frame = None
        for _ in range(max(1, int(frame_count))):
            success, color_frame, depth_frame = camera.get_frames()
            if success and color_frame is not None and depth_frame is not None:
                continue
            time.sleep(0.05)
        return color_frame, depth_frame

    @staticmethod
    def _camera_connected(camera):
        if camera is None:
            return False
        is_connected = getattr(camera, "is_connected", None)
        return True if is_connected is None else bool(is_connected)

    @staticmethod
    def _disconnect_camera(camera, label):
        if camera is None:
            return

        try:
            camera.disconnect()
        except Exception as exc:
            print(f"Warning: {label} disconnect failed: {exc}")

    def start_cameras(
        self,
        camera_width=None,
        camera_height=None,
        camera_fps=None,
        fisheye_camera_index=None,
        realsense_serial_number=None,
        camera_warmup_frames=10,
        fisheye_timeout=5.0,
        refresh=False,
    ):
        """Configure and open both cameras once.

        This is the method eval code should call during env initialization.
        """
        if (
            not refresh
            and self._camera_connected(self._fisheye_camera)
            and self._camera_connected(self._realsense_camera)
        ):
            return self

        if refresh:
            self.disconnect_cameras()

        width = self.camera_width if camera_width is None else camera_width
        height = self.camera_height if camera_height is None else camera_height
        fps = self.camera_fps if camera_fps is None else camera_fps
        fisheye_index = self.fisheye_camera_index if fisheye_camera_index is None else fisheye_camera_index
        serial = realsense_serial_number or self.realsense_serial_number or self.detect_realsense_serial()

        controller = self.connect_gripper()
        controller.set_camera_param(width, height, fps)
        if fisheye_index is not None:
            controller.set_fisheye_camera_index(fisheye_index)
        if serial is not None:
            controller.set_realsense_serial_number(serial)
        self._camera_config = {
            "width": width,
            "height": height,
            "fps": fps,
            "fisheye_index": fisheye_index,
            "realsense_serial": serial,
        }

        self._fisheye_camera = controller.get_fisheye_camera()
        if not self._camera_connected(self._fisheye_camera):
            raise RuntimeError("Failed to open fisheye camera")

        self._realsense_camera = controller.get_realsense_camera()
        if not self._camera_connected(self._realsense_camera):
            raise RuntimeError("Failed to open RealSense camera")

        fisheye_frame = self._wait_for_fisheye_frame(self._fisheye_camera, fisheye_timeout)
        if fisheye_frame is None:
            raise RuntimeError("Timed out waiting for fisheye frame during camera startup")

        color_frame, depth_frame = self._warmup_realsense(self._realsense_camera, camera_warmup_frames)
        if color_frame is None or depth_frame is None:
            raise RuntimeError("Failed to warm up RealSense camera")

        self._fisheye_camera_info = (
            self._fisheye_camera.get_camera_info() if hasattr(self._fisheye_camera, "get_camera_info") else {}
        )
        self._realsense_camera_info = (
            self._realsense_camera.get_camera_info() if hasattr(self._realsense_camera, "get_camera_info") else {}
        )
        print(
            "Cameras started: "
            f"fisheye={self._camera_shape(fisheye_frame)}, "
            f"realsense_color={self._camera_shape(color_frame)}, "
            f"realsense_depth={self._camera_shape(depth_frame)}"
        )
        return self

    def get_all_camera_observations(self, fisheye_timeout=5.0):
        if not self.cameras_ready:
            self.start_cameras(fisheye_timeout=fisheye_timeout)

        fisheye_frame = self._wait_for_fisheye_frame(self._fisheye_camera, fisheye_timeout)
        if fisheye_frame is None:
            raise RuntimeError("Timed out waiting for fisheye frame")

        success, color_frame, depth_frame = self._realsense_camera.get_frames()
        if not success or color_frame is None or depth_frame is None:
            raise RuntimeError("Failed to capture RealSense color/depth frames")

        timestamp = time.time()
        camera_config = self._camera_config or {
            "width": self.camera_width,
            "height": self.camera_height,
            "fps": self.camera_fps,
            "fisheye_index": self.fisheye_camera_index,
            "realsense_serial": self.realsense_serial_number,
        }

        observation = {
            "timestamp": timestamp,
            "camera_config": dict(camera_config),
            "images": {
                "fisheye": fisheye_frame,
                "realsense_color": color_frame,
            },
            "depth": {
                "realsense": depth_frame,
            },
            "cameras": {
                "fisheye": {
                    "image": fisheye_frame,
                    "camera_info": self._fisheye_camera_info,
                    "shape": tuple(fisheye_frame.shape),
                    "dtype": str(fisheye_frame.dtype),
                    "color_format": "BGR",
                },
                "realsense": {
                    "color": color_frame,
                    "depth": depth_frame,
                    "camera_info": self._realsense_camera_info,
                    "color_shape": tuple(color_frame.shape),
                    "depth_shape": tuple(depth_frame.shape),
                    "color_dtype": str(color_frame.dtype),
                    "depth_dtype": str(depth_frame.dtype),
                    "color_format": "BGR",
                    "depth_encoding": str(depth_frame.dtype),
                },
            },
        }
        print(
            "Camera observations captured: "
            f"fisheye={observation['cameras']['fisheye']['shape']}, "
            f"realsense_color={observation['cameras']['realsense']['color_shape']}, "
            f"realsense_depth={observation['cameras']['realsense']['depth_shape']}"
        )
        return observation

    def enable_gripper(self):
        controller = self.connect_gripper()
        if not controller.enable():
            raise RuntimeError("Failed to enable gripper")

        self._gripper_enabled = True
        time.sleep(0.5)
        print("Gripper enabled")
        return controller

    @staticmethod
    def _gripper_m_to_mm(distance_m):
        return float(distance_m) * 1000.0

    @staticmethod
    def _gripper_mm_to_m(distance_mm):
        return float(distance_mm) / 1000.0

    @staticmethod
    def _gripper_offset_mm(target_distance_mm):
        if target_distance_mm >= 85.0:
            return 0.0
        if target_distance_mm >= 60.0:
            return GRIPPER_OFFSET_MID_MM
        return GRIPPER_OFFSET_LOW_MM

    def set_gripper_distance(self, target_distance_m=None, label="Gripper"):
        """Set gripper using dataset/model units: meters."""
        controller = self.connect_gripper()
        if not self._gripper_enabled:
            self.enable_gripper()

        if target_distance_m is None:
            target_distance_m = self.gripper_distance_m
        target_distance_mm = self._gripper_m_to_mm(target_distance_m)
        offset_mm = self._gripper_offset_mm(target_distance_mm)
        command_distance_mm = max(0.0, target_distance_mm - offset_mm)
        if not controller.set_gripper_distance(command_distance_mm):
            raise RuntimeError(
                f"Failed to move gripper to {command_distance_mm:.1f} mm "
                f"(requested {target_distance_mm:.1f} mm, offset {offset_mm:.1f} mm)"
            )

        current_distance = controller.get_gripper_distance()
        current_text = "unknown" if current_distance is None else f"{current_distance:.1f} mm"
        print(
            f"{label}: target={target_distance_mm:.1f} mm, "
            f"command={command_distance_mm:.1f} mm, offset={offset_mm:.1f} mm, current={current_text}"
        )
        if current_distance is None:
            return None
        return self._gripper_mm_to_m(current_distance)

    def get_gripper_distance(self):
        controller = self.connect_gripper()
        distance_mm = controller.get_gripper_distance() 
        if distance_mm is None:
            raise RuntimeError("Failed to read gripper distance")
        return self._gripper_mm_to_m(distance_mm)

    def disconnect_gripper(self):
        if self._gripper is None:
            return

        try:
            if self._gripper_enabled:
                try:
                    self._gripper.disable()
                except Exception as exc:
                    print(f"Warning: gripper disable failed: {exc}")
        finally:
            try:
                self._gripper.disconnect()
            except Exception as exc:
                print(f"Warning: disconnect failed: {exc}")
            finally:
                self._gripper = None
                self._gripper_enabled = False

    def disconnect_cameras(self):
        self._disconnect_camera(self._fisheye_camera, "fisheye camera")
        self._disconnect_camera(self._realsense_camera, "RealSense camera")
        self._fisheye_camera = None
        self._realsense_camera = None
        self._fisheye_camera_info = {}
        self._realsense_camera_info = {}
        self._camera_config = None

    def close(self):
        self.disconnect_cameras()
        self.disconnect_gripper()
        self.disconnect_arm()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


Gripper = PikaRobot


def save_camera_observation(robot, observation, output_dir, prefix=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    stem = timestamp if prefix is None else f"{timestamp}_{prefix}"

    fisheye_path = output_dir / f"{stem}_fisheye.jpg"
    color_path = output_dir / f"{stem}_realsense_color.jpg"
    depth_raw_path = output_dir / f"{stem}_realsense_depth_raw.png"
    depth_vis_path = output_dir / f"{stem}_realsense_depth_vis.jpg"
    metadata_path = output_dir / f"{stem}_metadata.json"

    fisheye_image = observation["images"]["fisheye"]
    color_image = observation["images"]["realsense_color"]
    depth_image = observation["depth"]["realsense"]
    depth_vis = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)

    robot._write_image(fisheye_path, fisheye_image, "fisheye")
    robot._write_image(color_path, color_image, "realsense_color")
    robot._write_image(depth_raw_path, depth_image, "realsense_depth_raw")
    robot._write_image(depth_vis_path, depth_vis, "realsense_depth_vis")

    metadata = {
        "timestamp": observation["timestamp"],
        "camera_config": observation["camera_config"],
        "fisheye": {
            "camera_info": observation["cameras"]["fisheye"]["camera_info"],
            "shape": observation["cameras"]["fisheye"]["shape"],
            "dtype": observation["cameras"]["fisheye"]["dtype"],
            "color_format": observation["cameras"]["fisheye"]["color_format"],
        },
        "realsense": {
            "camera_info": observation["cameras"]["realsense"]["camera_info"],
            "color_shape": observation["cameras"]["realsense"]["color_shape"],
            "depth_shape": observation["cameras"]["realsense"]["depth_shape"],
            "color_dtype": observation["cameras"]["realsense"]["color_dtype"],
            "depth_dtype": observation["cameras"]["realsense"]["depth_dtype"],
            "color_format": observation["cameras"]["realsense"]["color_format"],
            "depth_encoding": observation["cameras"]["realsense"]["depth_encoding"],
            "depth_min": int(np.min(depth_image)),
            "depth_max": int(np.max(depth_image)),
        },
        "output_files": {
            "fisheye": str(fisheye_path.resolve()),
            "realsense_color": str(color_path.resolve()),
            "realsense_depth_raw": str(depth_raw_path.resolve()),
            "realsense_depth_vis": str(depth_vis_path.resolve()),
            "metadata": str(metadata_path.resolve()),
        },
    }
    metadata_path.write_text(json.dumps(robot._json_safe(metadata), indent=2), encoding="utf-8")
    print(f"metadata: {metadata_path.resolve()}")
    return metadata


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Run the arm or gripper demo.")
    subparsers = parser.add_subparsers(dest="demo", required=True)

    arm_parser = subparsers.add_parser("arm", help="Run the arm move demo")
    arm_parser.add_argument("--ip", default=DEFAULT_ARM_IP, help=f"Robot arm IP, default {DEFAULT_ARM_IP}")
    arm_parser.add_argument("--port", type=int, default=DEFAULT_ARM_PORT, help=f"Robot arm port, default {DEFAULT_ARM_PORT}")
    arm_parser.add_argument("--speed", type=int, default=DEFAULT_ARM_SPEED, help=f"Move speed, default {DEFAULT_ARM_SPEED}")
    arm_parser.add_argument(
        "--delta-pose",
        "--pose",
        dest="delta_pose",
        type=float,
        nargs=6,
        metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
        default=DEFAULT_ARM_DELTA_POSE,
        help="Relative pose increment in the form x y z rx ry rz",
    )

    gripper_parser = subparsers.add_parser("gripper", help="Set gripper distance in meters")
    gripper_parser.add_argument(
        "distance",
        nargs="?",
        type=float,
        default=DEFAULT_GRIPPER_DISTANCE_M,
        help="Target gripper distance in meters, default 0.09",
    )
    gripper_parser.add_argument("--port", default=DEFAULT_GRIPPER_PORT, help=f"Serial port, default {DEFAULT_GRIPPER_PORT}")

    gripper_camera_parser = subparsers.add_parser(
        "gripper-camera",
        help="Set gripper distance and capture both camera observations without connecting the arm",
    )
    gripper_camera_parser.add_argument(
        "distance",
        nargs="?",
        type=float,
        default=DEFAULT_GRIPPER_DISTANCE_M,
        help="Target gripper distance in meters, default 0.09",
    )
    gripper_camera_parser.add_argument("--port", default=DEFAULT_GRIPPER_PORT, help=f"Gripper serial port, default {DEFAULT_GRIPPER_PORT}")
    gripper_camera_parser.add_argument("--output-dir", type=Path, default=DEFAULT_CAMERA_OUTPUT_DIR, help="Directory for captured images")
    gripper_camera_parser.add_argument("--camera-width", type=int, default=DEFAULT_CAMERA_WIDTH)
    gripper_camera_parser.add_argument("--camera-height", type=int, default=DEFAULT_CAMERA_HEIGHT)
    gripper_camera_parser.add_argument("--camera-fps", type=int, default=DEFAULT_CAMERA_FPS)
    gripper_camera_parser.add_argument("--fisheye-index", type=int, default=DEFAULT_FISHEYE_CAMERA_INDEX)
    gripper_camera_parser.add_argument("--realsense-serial", default=os.environ.get("PIKA_REALSENSE_SERIAL", DEFAULT_REALSENSE_SERIAL_NUMBER))
    gripper_camera_parser.add_argument("--fisheye-timeout", type=float, default=5.0)
    gripper_camera_parser.add_argument(
        "--camera-warmup-frames",
        "--realsense-warmup",
        dest="camera_warmup_frames",
        type=int,
        default=10,
        help="Number of RealSense frames to read once during camera startup",
    )
    gripper_camera_parser.add_argument("--pika-sdk-root", type=Path, default=DEFAULT_PIKA_SDK_ROOT)

    camera_parser = subparsers.add_parser("camera", help="Capture gripper fisheye and RealSense camera images")
    camera_parser.add_argument("--port", default=DEFAULT_GRIPPER_PORT, help=f"Gripper serial port, default {DEFAULT_GRIPPER_PORT}")
    camera_parser.add_argument("--output-dir", type=Path, default=DEFAULT_CAMERA_OUTPUT_DIR, help="Directory for captured images")
    camera_parser.add_argument("--camera-width", type=int, default=DEFAULT_CAMERA_WIDTH)
    camera_parser.add_argument("--camera-height", type=int, default=DEFAULT_CAMERA_HEIGHT)
    camera_parser.add_argument("--camera-fps", type=int, default=DEFAULT_CAMERA_FPS)
    camera_parser.add_argument("--fisheye-index", type=int, default=DEFAULT_FISHEYE_CAMERA_INDEX)
    camera_parser.add_argument("--realsense-serial", default=os.environ.get("PIKA_REALSENSE_SERIAL", DEFAULT_REALSENSE_SERIAL_NUMBER))
    camera_parser.add_argument("--fisheye-timeout", type=float, default=5.0)
    camera_parser.add_argument(
        "--camera-warmup-frames",
        "--realsense-warmup",
        dest="camera_warmup_frames",
        type=int,
        default=10,
        help="Number of RealSense frames to read once during camera startup",
    )
    camera_parser.add_argument("--pika-sdk-root", type=Path, default=DEFAULT_PIKA_SDK_ROOT)

    observe_parser = subparsers.add_parser("observe", help="Return all camera observations for model inference")
    observe_parser.add_argument("--port", default=DEFAULT_GRIPPER_PORT, help=f"Gripper serial port, default {DEFAULT_GRIPPER_PORT}")
    observe_parser.add_argument("--camera-width", type=int, default=DEFAULT_CAMERA_WIDTH)
    observe_parser.add_argument("--camera-height", type=int, default=DEFAULT_CAMERA_HEIGHT)
    observe_parser.add_argument("--camera-fps", type=int, default=DEFAULT_CAMERA_FPS)
    observe_parser.add_argument("--fisheye-index", type=int, default=DEFAULT_FISHEYE_CAMERA_INDEX)
    observe_parser.add_argument("--realsense-serial", default=os.environ.get("PIKA_REALSENSE_SERIAL", DEFAULT_REALSENSE_SERIAL_NUMBER))
    observe_parser.add_argument("--fisheye-timeout", type=float, default=5.0)
    observe_parser.add_argument(
        "--camera-warmup-frames",
        "--realsense-warmup",
        dest="camera_warmup_frames",
        type=int,
        default=10,
        help="Number of RealSense frames to read once during camera startup",
    )
    observe_parser.add_argument("--refresh", action="store_true", help="Reconnect camera objects before capturing")
    observe_parser.add_argument("--pika-sdk-root", type=Path, default=DEFAULT_PIKA_SDK_ROOT)

    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)

    robot = PikaRobot(
        arm_ip=getattr(args, "ip", DEFAULT_ARM_IP),
        arm_port=getattr(args, "port", DEFAULT_ARM_PORT) if args.demo == "arm" else DEFAULT_ARM_PORT,
        gripper_port=getattr(args, "port", DEFAULT_GRIPPER_PORT) if args.demo in {"gripper", "gripper-camera", "camera", "observe"} else DEFAULT_GRIPPER_PORT,
        camera_width=getattr(args, "camera_width", DEFAULT_CAMERA_WIDTH),
        camera_height=getattr(args, "camera_height", DEFAULT_CAMERA_HEIGHT),
        camera_fps=getattr(args, "camera_fps", DEFAULT_CAMERA_FPS),
        fisheye_camera_index=getattr(args, "fisheye_index", DEFAULT_FISHEYE_CAMERA_INDEX),
        realsense_serial_number=getattr(args, "realsense_serial", DEFAULT_REALSENSE_SERIAL_NUMBER),
        pika_sdk_root=getattr(args, "pika_sdk_root", DEFAULT_PIKA_SDK_ROOT),
        arm_delta_pose=getattr(args, "delta_pose", None),
        arm_speed=getattr(args, "speed", DEFAULT_ARM_SPEED),
        gripper_distance_m=getattr(args, "distance", DEFAULT_GRIPPER_DISTANCE_M),
    )

    try:
        if args.demo == "arm":
            robot.start(connect_arm=True, connect_gripper=False, connect_cameras=False)
            robot.move_arm(args.delta_pose, args.speed)
        elif args.demo == "camera":
            robot.start(
                connect_arm=False,
                connect_gripper=True,
                connect_cameras=True,
                camera_warmup_frames=args.camera_warmup_frames,
                fisheye_timeout=args.fisheye_timeout,
            )
            observation = robot.get_all_camera_observations(fisheye_timeout=args.fisheye_timeout)
            save_camera_observation(robot, observation, args.output_dir)
        elif args.demo == "gripper-camera":
            robot.start(
                connect_arm=False,
                connect_gripper=True,
                connect_cameras=True,
                camera_warmup_frames=args.camera_warmup_frames,
                fisheye_timeout=args.fisheye_timeout,
            )
            robot.set_gripper_distance(args.distance)
            observation = robot.get_all_camera_observations(fisheye_timeout=args.fisheye_timeout)
            save_camera_observation(robot, observation, args.output_dir, prefix="gripper")
        elif args.demo == "observe":
            robot.start(
                connect_arm=False,
                connect_gripper=True,
                connect_cameras=False,
            )
            robot.start_cameras(
                camera_width=args.camera_width,
                camera_height=args.camera_height,
                camera_fps=args.camera_fps,
                fisheye_camera_index=args.fisheye_index,
                realsense_serial_number=args.realsense_serial,
                camera_warmup_frames=args.camera_warmup_frames,
                fisheye_timeout=args.fisheye_timeout,
                refresh=args.refresh,
            )
            observation = robot.get_all_camera_observations(fisheye_timeout=args.fisheye_timeout)
            print("Observation keys:", sorted(observation.keys()))
            print("Image keys:", sorted(observation["images"].keys()))
            print("Depth keys:", sorted(observation["depth"].keys()))
            print("Fisheye dtype:", observation["cameras"]["fisheye"]["dtype"])
            print("RealSense color dtype:", observation["cameras"]["realsense"]["color_dtype"])
            print("RealSense depth dtype:", observation["cameras"]["realsense"]["depth_dtype"])
        else:
            robot.start(connect_arm=False, connect_gripper=True, connect_cameras=False)
            robot.set_gripper_distance(args.distance)
        return 0
    except Exception as exc:
        print(f"Error: {exc}")
        return 1
    finally:
        robot.close()


if __name__ == "__main__":
    raise SystemExit(main())
