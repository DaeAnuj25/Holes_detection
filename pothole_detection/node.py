"""ROS 2 RGB + Depth pothole detection node with embedded local dashboard.

Features:
  * Synchronized RGB + Depth (32FC1 meters / 16UC1 mm) input using
    message_filters.ApproximateTimeSynchronizer, throttled to max 5 FPS.
  * Grayscale-first YOLO inference (RGB -> mono8 replicated to 3 channels ->
    new_model.pt).
  * Parallel deterministic 3D Depth Crater Detector (RANSAC ground plane fit +
    connected-component depression clustering) whenever depth frames are active,
    catching smooth-rimmed craters that YOLO misses and deduplicating overlaps.
  * Front/outer rim depth sampling + slope-invariant depression verification.
  * ROS 2 tf2 transform lookup (base_link -> camera_optical_frame) with
    configurable static mount transform fallback for accurate rover distance
    and 3D (x, y, z) coordinates.
  * Graceful RGB-only fallback (null distances) when no depth topic is active
    (e.g., when testing with test_image_publisher).
  * Live local web dashboard with runtime RGB, Depth, and Output topic routing.
"""
import json
import os
import queue
import re
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber as MFSubscriber
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
import tf2_ros

from .distance import (
    CameraIntrinsics,
    DepthGeometryDetector,
    DistanceEstimator,
    RigidTransform,
    merge_yolo_and_depth_detections,
    normalize_depth_image,
)


TOPIC_REGEX = re.compile(r'/[A-Za-z_][A-Za-z0-9_]*(/[A-Za-z_][A-Za-z0-9_]*)*')


class DashboardState:
    """Thread-safe telemetry snapshot shared between ROS callbacks and HTTP UI."""

    def __init__(self):
        self.lock = threading.Lock()
        self.started = time.monotonic()
        self.data = {
            'running': True,
            'input_topic': '',
            'depth_topic': '',
            'camera_info_topic': '',
            'output_topic': '',
            'depth_active': False,
            'cliff_detected': False,
            'tf_source': 'none',
            'base_frame': 'base_link',
            'model': '',
            'fps_limit': 5.0,
            'processed_frames': 0,
            'skipped_frames': 0,
            'last_inference_ms': None,
            'last_error': None,
            'detections': [],
            'last_result': None,
            'topics': [],
            'preview': None,
        }

    def update(self, **values):
        with self.lock:
            self.data.update(values)

    def snapshot(self):
        with self.lock:
            result = dict(self.data)
            result.pop('preview', None)
            result['uptime_s'] = round(time.monotonic() - self.started, 1)
            try:
                result['system_load_1m'] = round(os.getloadavg()[0], 2)
            except (AttributeError, OSError):
                result['system_load_1m'] = None
            try:
                pages = int(Path('/proc/self/statm').read_text().split()[1])
                result['process_rss_mb'] = round(
                    pages * os.sysconf('SC_PAGE_SIZE') / 1048576, 1
                )
            except (OSError, ValueError, IndexError):
                result['process_rss_mb'] = None
            return result

    def preview(self):
        with self.lock:
            return self.data.get('preview')


class DashboardHandler(BaseHTTPRequestHandler):
    state = None
    html_path = None
    config_queue = None

    def log_message(self, fmt, *args):
        # Keep HTTP polling from flooding the ROS terminal.
        return

    def _send(self, status, body, content_type):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/':
            try:
                self._send(
                    200,
                    Path(self.html_path).read_bytes(),
                    'text/html; charset=utf-8',
                )
            except OSError:
                self._send(500, b'Dashboard web files are missing.', 'text/plain')
        elif path == '/api/status':
            self._send(
                200,
                json.dumps(self.state.snapshot()).encode(),
                'application/json',
            )
        elif path == '/api/preview.jpg':
            image = self.state.preview()
            if image:
                self._send(200, image, 'image/jpeg')
            else:
                self._send(404, b'No camera frame yet', 'text/plain')
        else:
            self._send(404, b'Not found', 'text/plain')

    def do_POST(self):
        if urlparse(self.path).path != '/api/config':
            self._send(404, b'Not found', 'text/plain')
            return
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if size > 8192 or size <= 0:
                raise ValueError('Request body must be between 1 and 8192 bytes')
            body = json.loads(self.rfile.read(size))
            if (
                not isinstance(body, dict)
                or not isinstance(body.get('input_topic'), str)
                or not isinstance(body.get('output_topic'), str)
            ):
                raise ValueError('Provide input_topic and output_topic as strings')

            input_topic = body['input_topic'].strip()
            output_topic = body['output_topic'].strip()
            depth_topic_raw = body.get('depth_topic', None)
            if depth_topic_raw is not None and not isinstance(depth_topic_raw, str):
                raise ValueError('depth_topic must be a string (or empty for RGB-only)')
            depth_topic = None if depth_topic_raw is None else depth_topic_raw.strip()

            if not TOPIC_REGEX.fullmatch(input_topic) or not TOPIC_REGEX.fullmatch(output_topic):
                raise ValueError('Use valid absolute ROS topic names, e.g. /camera/image_raw')
            if depth_topic is not None and depth_topic != '' and not TOPIC_REGEX.fullmatch(depth_topic):
                raise ValueError(
                    'Depth topic must be empty (RGB-only) or a valid absolute ROS topic, '
                    'e.g. /camera/depth/image_raw'
                )

            update = {
                'input_topic': input_topic,
                'output_topic': output_topic,
            }
            if depth_topic is not None:
                update['depth_topic'] = depth_topic
            self.config_queue.put(update)
            self._send(202, json.dumps({'accepted': True}).encode(), 'application/json')
        except (ValueError, json.JSONDecodeError) as exc:
            self._send(400, json.dumps({'error': str(exc)}).encode(), 'application/json')


class PotholeDetector(Node):
    def __init__(self):
        super().__init__('pothole_detector')
        # Existing parameters (backward compatible)
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('detections_topic', '/pothole/detections')
        self.declare_parameter('model_path', '')
        self.declare_parameter('confidence_threshold', 0.25)
        self.declare_parameter('dashboard_host', '127.0.0.1')
        self.declare_parameter('dashboard_port', 8080)

        # RGB + Depth fusion parameters
        self.declare_parameter('depth_topic', '/camera/depth/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera_info')
        self.declare_parameter('sync_slop_s', 0.15)
        self.declare_parameter('depth_timeout_s', 1.5)
        self.declare_parameter('min_depth_m', 0.15)
        self.declare_parameter('max_depth_m', 25.0)
        self.declare_parameter('min_depression_m', 0.03)
        self.declare_parameter('camera_hfov_rad', 1.2217)

        # Parallel 3D Depth Crater Detector parameters
        self.declare_parameter('enable_depth_geometry_detector', True)
        self.declare_parameter('depth_hole_min_drop_m', 0.06)
        self.declare_parameter('depth_hole_min_radius_m', 0.15)
        self.declare_parameter('depth_hole_max_radius_m', 2.5)
        self.declare_parameter('depth_hole_min_range_m', 0.5)
        self.declare_parameter('depth_hole_max_range_m', 5.0)
        self.declare_parameter('depth_hole_stride', 4)

        # TF2 & configurable static fallback transform (base_link -> camera_link)
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('camera_frame', 'camera_link')
        self.declare_parameter('camera_optical_frame', 'camera_optical_frame')
        self.declare_parameter('camera_mount_x', 0.32)
        self.declare_parameter('camera_mount_y', 0.0)
        self.declare_parameter('camera_mount_z', 0.44)
        self.declare_parameter('camera_mount_roll', 0.0)
        self.declare_parameter('camera_mount_pitch', 0.32)
        self.declare_parameter('camera_mount_yaw', 0.0)

        self.state = DashboardState()
        self.config_queue = queue.Queue()
        self.bridge = CvBridge()
        self.estimator = DistanceEstimator(
            min_depth_m=float(self.get_parameter('min_depth_m').value),
            max_depth_m=float(self.get_parameter('max_depth_m').value),
            min_depression_m=float(self.get_parameter('min_depression_m').value),
        )
        self.depth_detector = DepthGeometryDetector(
            min_range_m=float(self.get_parameter('depth_hole_min_range_m').value),
            max_range_m=float(self.get_parameter('depth_hole_max_range_m').value),
            min_drop_m=float(self.get_parameter('depth_hole_min_drop_m').value),
            min_radius_m=float(self.get_parameter('depth_hole_min_radius_m').value),
            max_radius_m=float(self.get_parameter('depth_hole_max_radius_m').value),
            stride=int(self.get_parameter('depth_hole_stride').value),
        )

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.last_inference_time = 0.0
        self._last_depth_mono = 0.0
        self.camera_intrinsics = None
        self.model = self._load_model()
        self.model_path = self._model_path()

        self.publisher = None
        self.rgb_sub = None
        self.depth_sub = None
        self.sync = None
        self.camera_info_sub = None
        self.input_topic = ''
        self.depth_topic = ''
        self.output_topic = ''
        self.camera_info_topic = str(self.get_parameter('camera_info_topic').value).strip()

        if self.camera_info_topic:
            self.camera_info_sub = self.create_subscription(
                CameraInfo,
                self.camera_info_topic,
                self._camera_info_callback,
                qos_profile_sensor_data,
            )

        self._set_topics(
            str(self.get_parameter('image_topic').value).strip(),
            str(self.get_parameter('depth_topic').value).strip(),
            str(self.get_parameter('detections_topic').value).strip(),
        )
        self.state.update(
            model=self.model_path,
            fps_limit=5.0,
            camera_info_topic=self.camera_info_topic,
            base_frame=str(self.get_parameter('base_frame').value),
        )
        self.config_timer = self.create_timer(0.25, self._apply_pending_config)
        self.topics_timer = self.create_timer(1.0, self._refresh_topic_list)
        self._start_dashboard()
        self.get_logger().info(
            'Pothole detector ready. RGB=%s Depth=%s Output=%s (3D depth geometry=%s)'
            % (
                self.input_topic,
                self.depth_topic or '(disabled)',
                self.output_topic,
                bool(self.get_parameter('enable_depth_geometry_detector').value),
            )
        )

    def _model_path(self):
        configured = self.get_parameter('model_path').value
        if configured:
            return str(Path(configured).expanduser().resolve())
        repo_model = Path(__file__).resolve().parents[1] / 'new_model.pt'
        if repo_model.is_file():
            return str(repo_model)
        return str(Path(get_package_share_directory('pothole_detection')) / 'new_model.pt')

    def _load_model(self):
        path = self._model_path()
        if not Path(path).is_file():
            raise FileNotFoundError('Model not found: %s (set model_path)' % path)
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError('Ultralytics is missing; install requirements.txt') from exc
        self.get_logger().info('Loading model: %s' % path)
        return YOLO(path)

    def _destroy_mf_subscriber(self, mf_sub):
        if mf_sub is None:
            return
        inner = getattr(mf_sub, 'sub', None)
        if inner is not None:
            try:
                self.destroy_subscription(inner)
            except Exception:
                pass

    def _set_topics(self, input_topic, depth_topic, output_topic):
        self._destroy_mf_subscriber(self.rgb_sub)
        self._destroy_mf_subscriber(self.depth_sub)
        self.rgb_sub = None
        self.depth_sub = None
        self.sync = None
        self._last_depth_mono = 0.0

        if self.publisher is not None:
            self.destroy_publisher(self.publisher)

        self.input_topic = input_topic
        self.depth_topic = depth_topic
        self.output_topic = output_topic
        self.publisher = self.create_publisher(String, output_topic, 10)

        self.rgb_sub = MFSubscriber(
            self, Image, input_topic, qos_profile=qos_profile_sensor_data
        )
        self.rgb_sub.registerCallback(self._rgb_fallback_callback)

        if depth_topic:
            self.depth_sub = MFSubscriber(
                self, Image, depth_topic, qos_profile=qos_profile_sensor_data
            )
            self.depth_sub.registerCallback(self._on_depth_heartbeat)
            slop = float(self.get_parameter('sync_slop_s').value)
            self.sync = ApproximateTimeSynchronizer(
                [self.rgb_sub, self.depth_sub],
                queue_size=10,
                slop=slop,
            )
            self.sync.registerCallback(self._synced_callback)

        self.state.update(
            input_topic=input_topic,
            depth_topic=depth_topic,
            output_topic=output_topic,
            depth_active=False,
            cliff_detected=False,
            last_error=None,
        )
        self.get_logger().info(
            'Topics set: RGB=%s Depth=%s -> JSON String %s'
            % (input_topic, depth_topic or '(RGB-only)', output_topic)
        )

    def _apply_pending_config(self):
        latest = None
        while True:
            try:
                latest = self.config_queue.get_nowait()
            except queue.Empty:
                break
        if not latest:
            return
        new_input = latest.get('input_topic', self.input_topic)
        new_depth = latest.get('depth_topic', self.depth_topic)
        new_output = latest.get('output_topic', self.output_topic)
        if (
            new_input != self.input_topic
            or new_depth != self.depth_topic
            or new_output != self.output_topic
        ):
            self._set_topics(new_input, new_depth, new_output)

    def _refresh_topic_list(self):
        topics = sorted(
            name
            for name, types in self.get_topic_names_and_types()
            if 'sensor_msgs/msg/Image' in types
        )
        self.state.update(topics=topics)

    def _camera_info_callback(self, msg: CameraInfo):
        try:
            self.camera_intrinsics = CameraIntrinsics.from_k_matrix(
                msg.k, msg.width, msg.height
            )
        except Exception as exc:
            self.get_logger().warning('Ignoring invalid CameraInfo: %s' % exc)

    def _on_depth_heartbeat(self, _depth_msg: Image):
        self._last_depth_mono = time.monotonic()

    def _rgb_fallback_callback(self, rgb_msg: Image):
        if self.depth_topic:
            timeout = float(self.get_parameter('depth_timeout_s').value)
            if (time.monotonic() - self._last_depth_mono) <= timeout:
                return
        self._process_frame(rgb_msg, depth_msg=None)

    def _synced_callback(self, rgb_msg: Image, depth_msg: Image):
        self._last_depth_mono = time.monotonic()
        self._process_frame(rgb_msg, depth_msg=depth_msg)

    def _resolve_base_to_optical_tf(self, frame_id: str):
        """Resolve rigid transform from optical frame -> base_link via tf2 or static params."""
        base_frame = str(self.get_parameter('base_frame').value)
        optical_default = str(self.get_parameter('camera_optical_frame').value)

        candidate_frames = []
        if frame_id:
            candidate_frames.append(frame_id)
        if optical_default and optical_default not in candidate_frames:
            candidate_frames.append(optical_default)

        for src_frame in candidate_frames:
            try:
                tf_msg = self.tf_buffer.lookup_transform(
                    base_frame, src_frame, Time()
                )
                t = tf_msg.transform.translation
                q = tf_msg.transform.rotation
                return (
                    RigidTransform.from_translation_quaternion(
                        t.x, t.y, t.z, q.x, q.y, q.z, q.w
                    ),
                    'tf2',
                )
            except Exception:
                continue

        mount_tf = RigidTransform.from_xyz_rpy(
            float(self.get_parameter('camera_mount_x').value),
            float(self.get_parameter('camera_mount_y').value),
            float(self.get_parameter('camera_mount_z').value),
            float(self.get_parameter('camera_mount_roll').value),
            float(self.get_parameter('camera_mount_pitch').value),
            float(self.get_parameter('camera_mount_yaw').value),
        )
        base_to_optical = mount_tf.compose(RigidTransform.camera_link_to_optical())
        return base_to_optical, 'static_params'

    def _process_frame(self, rgb_msg: Image, depth_msg=None):
        now = time.monotonic()
        if now - self.last_inference_time < 0.2:
            with self.state.lock:
                self.state.data['skipped_frames'] += 1
            return
        self.last_inference_time = now
        started = time.perf_counter()
        try:
            # Always convert RGB input to mono8 grayscale before running YOLO.
            gray = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='mono8')
            if gray.ndim != 2:
                gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
            model_input = np.repeat(gray[:, :, None], 3, axis=2)

            depth_array = None
            depth_active = False
            cliff_detected = False
            base_to_optical = None
            tf_source = 'none'
            intrinsics = self.camera_intrinsics

            if depth_msg is not None:
                raw_depth = self.bridge.imgmsg_to_cv2(
                    depth_msg, desired_encoding='passthrough'
                )
                depth_array = normalize_depth_image(raw_depth, depth_msg.encoding)
                depth_active = True
                if intrinsics is None:
                    hfov = float(self.get_parameter('camera_hfov_rad').value)
                    intrinsics = CameraIntrinsics.from_hfov(
                        depth_array.shape[1], depth_array.shape[0], hfov
                    )
                frame_hint = depth_msg.header.frame_id or rgb_msg.header.frame_id
                base_to_optical, tf_source = self._resolve_base_to_optical_tf(frame_hint)

            confidence = float(self.get_parameter('confidence_threshold').value)
            results = self.model.predict(
                source=model_input, conf=confidence, verbose=False
            )
            result = results[0]
            yolo_detections = self._parse_detections(
                result,
                gray.shape,
                depth_array=depth_array,
                intrinsics=intrinsics,
                base_to_optical=base_to_optical,
                tf_source=tf_source,
            )

            # Run deterministic 3D Depth Crater Detector in parallel whenever depth is active.
            if (
                depth_active
                and bool(self.get_parameter('enable_depth_geometry_detector').value)
            ):
                depth_detections, cliff_detected = self.depth_detector.detect(
                    depth_array,
                    gray.shape,
                    intrinsics=intrinsics,
                    base_to_optical=base_to_optical,
                    tf_source=tf_source,
                )
                detections = merge_yolo_and_depth_detections(
                    yolo_detections, depth_detections
                )
            else:
                detections = yolo_detections

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            base_frame = str(self.get_parameter('base_frame').value)
            if depth_active:
                note = (
                    'RGB+Depth fusion + 3D depth geometry active (%s, frame %s).'
                    % (tf_source, base_frame)
                )
            else:
                note = (
                    'RGB-only fallback: no active depth topic; distances are null.'
                )

            payload = {
                'stamp': datetime.now(timezone.utc).isoformat(),
                'frame_id': rgb_msg.header.frame_id,
                'base_frame': base_frame,
                'depth_active': depth_active,
                'depth_topic': self.depth_topic if depth_active else '',
                'cliff_detected': cliff_detected,
                'tf_source': tf_source,
                'image': {
                    'width': int(gray.shape[1]),
                    'height': int(gray.shape[0]),
                    'encoding_used_for_inference': 'grayscale replicated to 3 channels',
                },
                'processing_ms': round(elapsed_ms, 2),
                'distance_note': note,
                'detections': detections,
            }
            out = String()
            out.data = json.dumps(payload, separators=(',', ':'))
            self.publisher.publish(out)

            preview = self._make_preview(gray, detections, cliff_detected=cliff_detected)
            ok, encoded = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 82])
            with self.state.lock:
                self.state.data.update(
                    processed_frames=self.state.data['processed_frames'] + 1,
                    last_inference_ms=round(elapsed_ms, 2),
                    depth_active=depth_active,
                    cliff_detected=cliff_detected,
                    tf_source=tf_source,
                    detections=detections,
                    last_result=payload,
                    preview=encoded.tobytes() if ok else None,
                    last_error=None,
                )
        except Exception as exc:  # Keep the node alive for transient bad frames.
            self.state.update(last_error=str(exc))
            self.get_logger().error('Frame processing failed: %s' % exc)

    def _parse_detections(
        self,
        result,
        image_shape,
        depth_array=None,
        intrinsics=None,
        base_to_optical=None,
        tf_source='none',
    ):
        detections = []
        boxes = getattr(result, 'boxes', None)
        if boxes is None:
            return detections
        names = getattr(result, 'names', {}) or getattr(self.model, 'names', {}) or {}
        for i, coords in enumerate(boxes.xyxy.cpu().numpy()):
            class_id = int(boxes.cls[i].item())
            score = float(boxes.conf[i].item())
            bbox = [round(float(value), 2) for value in coords]
            if depth_array is not None:
                estimate = self.estimator.estimate_from_depth(
                    bbox,
                    image_shape,
                    depth_array,
                    intrinsics=intrinsics,
                    base_to_optical=base_to_optical,
                    tf_source=tf_source,
                )
            else:
                estimate = self.estimator.estimate(bbox, image_shape)

            detections.append({
                'class_id': class_id,
                'class_name': (
                    str(names.get(class_id, class_id))
                    if hasattr(names, 'get')
                    else str(class_id)
                ),
                'source': 'yolo',
                'confidence': round(score, 4),
                'bbox_xyxy_px': bbox,
                'center_px': [
                    round((bbox[0] + bbox[2]) / 2, 2),
                    round((bbox[1] + bbox[3]) / 2, 2),
                ],
                'distance_camera_m': estimate.camera_m,
                'distance_rover_m': estimate.rover_m,
                'position_camera_m': estimate.position_camera_m,
                'position_rover_m': estimate.position_rover_m,
                'estimated_radius_m': estimate.estimated_radius_m,
                'hole_verification': (
                    estimate.hole_verification.as_dict()
                    if estimate.hole_verification is not None
                    else None
                ),
                'distance': estimate.as_dict(),
            })
        return detections

    @staticmethod
    def _make_preview(gray, detections, cliff_detected=False):
        view = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if cliff_detected:
            cv2.rectangle(view, (0, 0), (view.shape[1], 30), (30, 30, 210), -1)
            cv2.putText(
                view,
                'CLIFF / TERRAIN EDGE DETECTED AHEAD',
                (12, 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (255, 255, 255),
                2,
            )

        for detection in detections:
            x1, y1, x2, y2 = map(int, detection['bbox_xyxy_px'])
            source = detection.get('source', 'yolo')
            ver = detection.get('hole_verification') or {}
            is_dep = ver.get('is_depression')

            if source == 'depth_geometry':
                # Distinct orange box for 3D depth geometry craters
                color = (0, 165, 255)
            elif is_dep is True:
                color = (60, 230, 140)  # verified YOLO depression: green
            elif is_dep is False:
                color = (70, 190, 255)  # flat/unverified YOLO box: amber
            else:
                color = (40, 220, 120)

            cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
            label = '%s %.0f%%' % (
                detection['class_name'],
                detection['confidence'] * 100,
            )
            cam_d = detection.get('distance_camera_m')
            rov_d = detection.get('distance_rover_m')
            if rov_d is not None:
                label += ' | rov %.2fm' % rov_d
            elif cam_d is not None:
                label += ' | cam %.2fm' % cam_d
            if source == 'depth_geometry':
                label += ' [3D]'
            elif is_dep is True:
                label += ' [HOLE]'
            elif is_dep is False:
                label += ' [FLAT]'

            cv2.putText(
                view,
                label,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                color,
                2,
            )
        return view

    def _start_dashboard(self):
        handler = type('BoundDashboardHandler', (DashboardHandler,), {})
        handler.state = self.state
        handler.config_queue = self.config_queue
        try:
            share = Path(get_package_share_directory('pothole_detection'))
        except Exception:
            share = Path(__file__).resolve().parents[1]
        handler.html_path = str(share / 'web' / 'index.html')
        host = str(self.get_parameter('dashboard_host').value)
        port = int(self.get_parameter('dashboard_port').value)
        self.http_server = ThreadingHTTPServer((host, port), handler)
        self.http_thread = threading.Thread(
            target=self.http_server.serve_forever,
            name='pothole-dashboard',
            daemon=True,
        )
        self.http_thread.start()
        self.get_logger().info('Dashboard: http://%s:%d' % (host, port))

    def destroy_node(self):
        if hasattr(self, 'http_server'):
            self.http_server.shutdown()
            self.http_server.server_close()
        self.state.update(running=False)
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PotholeDetector()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
