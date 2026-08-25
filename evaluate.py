# Copyright 2026 Limx Dynamics
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Evaluation entry point for Isaac Sim with a ROS bridge.

Launches Isaac Sim in headless or GUI mode, bridges observations/actions
between the simulator and a VLA policy over ROS, and runs configurable
evaluation episodes for a given task.
"""

import os

from omni.isaac.kit import SimulationApp

from rendering import RendererConfig, should_render_action, \
    validate_render_interval

headless = os.environ.get('FLUXBISIM_HEADLESS', '1').lower() not in {
    '0', 'false', 'no'
}
renderer_config = RendererConfig.from_env()
sim_app = SimulationApp(
    renderer_config.simulation_app_options(headless),
    experience=renderer_config.experience(),
)

import argparse  # noqa: E402
import carb  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
import rootutils  # noqa: E402
import rospy  # noqa: E402
import yaml  # noqa: E402
from cv_bridge import CvBridge  # noqa: E402
from sensor_msgs.msg import Image, JointState  # noqa: E402
from std_msgs.msg import Header, Int32, String  # noqa: E402

rootutils.setup_root(__file__, pythonpath=True)

from isaacsim.core.utils.types import ArticulationAction  # noqa: E402

from envs import IsaacsimEnv  # noqa: E402


renderer_settings = carb.settings.get_settings()


def apply_renderer_settings():
    """Apply and verify renderer state before camera products are created."""
    renderer_config.apply(
        renderer_settings,
        rep.settings,
        omni.usd.get_context().get_stage(),
    )


apply_renderer_settings()
sim_app.update()


class SparseRenderError(RuntimeError):
    """Raised when a sparse render cannot be matched to the current state."""


# Mapping from internal camera names to ROS topic prefixes.
CAMERA_NAME_TO_TOPIC = {
    'left_cam': 'camera_l',
    'right_cam': 'camera_r',
    'head_cam': 'camera_f',
}

# Built-in presets for CLI task names. Each entry selects the simulator scene,
# task config, episode step budget and object-name environment variables.
EVAL_TASK_PRESETS = {
    'close_box': {
        'env': 'industry',
        'config': 'data_collect/close_box/box_close_config.yaml',
        'max_steps': 1760,
        'env_vars': [
            ('nut', 'NUT_NAME', 'nut'),
            ('box', 'BOX_NAME', 'box'),
        ],
    },
    'handover_book': {
        'env':
        'apartment',
        'config':
        'data_collect/handover_book/book_handover_config.yaml',
        'max_steps':
        1280,
        'env_vars': [
            ('book', 'BOOK_NAME', 'book'),
            ('bookend', 'BOOKEND_NAME', 'bookend'),
        ],
    },
    'pick_place_banana': {
        'env':
        'kitchen',
        'config':
        'data_collect/pick_place_fruit/banana_pick_place_config.yaml',
        'max_steps':
        1280,
        'env_vars': [
            ('fruit', 'FRUIT_NAME', 'banana'),
            ('plate', 'PLATE_NAME', 'plate'),
        ],
    },
    'pull_push_drawer': {
        'env':
        'apartment',
        'config':
        'data_collect/pull_push_drawer/drawer_pull_push_config.yaml',
        'max_steps':
        1280,
        'env_vars': [
            ('object', 'OBJECT_NAME', 'apple_drawer'),
            ('drawer', 'DRAWER_NAME', 'drawer'),
        ],
    },
    'screw_pitcher_lid': {
        'env':
        'apartmentshort',
        'config':
        'data_collect/screw_pitcher_lid/pitcher_lid_screw_config.yaml',
        'max_steps':
        1280,
        'env_vars': [
            ('pitcher', 'PITCHER_NAME', 'pitcher'),
            ('pitcherlid', 'LID_NAME', 'pitcherlid'),
        ],
    },
}


class IsaacSimROSBridge:
    """Bridge between Isaac Sim and ROS for policy evaluation.

    The bridge publishes camera images and joint states, subscribes to arm
    action commands, applies them in the simulator and tracks task completion
    across multiple episodes.
    """

    def __init__(
        self,
        config_path: str,
        max_steps: int,
        num_episodes: int,
        save_images: bool,
        chunk_size: int,
        realtime: bool,
        control_rate: float,
        render_interval: int,
    ):
        """Initialize the ROS node, the Isaac Sim environment and IO buffers.

        Args:
            config_path: Path to the YAML config describing the task and cameras.
            max_steps: Maximum simulation steps allowed per episode.
            num_episodes: Total number of episodes to evaluate.
            save_images: If True, save head-camera frames to disk.
            chunk_size: Number of actions contained in one VLA action chunk.
            realtime: Pace action execution against wall-clock time.
            control_rate: Wall-clock action rate used in realtime mode.
            render_interval: Render every Nth action in Path Tracing mode.
        """
        rospy.init_node('isaacsim_ros_bridge', anonymous=True)
        self.realtime = realtime
        self.control_rate = control_rate
        self.rate = rospy.Rate(control_rate) if realtime else None

        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.config.setdefault('physics_dt', 1.0 / 120.0)
        self.config.setdefault('rendering_dt', 1.0 / 30.0)

        self.max_steps = max_steps
        self.num_episodes = num_episodes
        self.save_images = save_images
        self.chunk_size = chunk_size
        self.render_interval = render_interval
        self.sparse_rendering = render_interval > 1

        # Buffer trajectory points by action index. In fast mode this event
        # wakes the loop as soon as a ROS callback adds a command, instead of
        # polling or sleeping at a fixed control rate.
        self.pending_joint_commands = {}
        self.current_chunk_id = None
        self.executed_chunk_actions = 0
        self.current_chunk_started_at = None
        self.command_event = threading.Event()

        self.env = IsaacsimEnv(
            self.config,
            before_camera_init=apply_renderer_settings,
        )
        self.env.reset()

        self._warm_up_environment()
        renderer_config.verify(
            renderer_settings,
            omni.usd.get_context().get_stage(),
        )

        self.cv_bridge = CvBridge()

        self.head_cam_frame_count = 0
        self.current_episode = -1
        self.head_cam_save_dir = None
        self.head_cam_base_dir = None
        if self.save_images:
            self.head_cam_base_dir = os.path.join(os.getcwd(), 'saved_images',
                                                  'head_cam')
            os.makedirs(self.head_cam_base_dir, exist_ok=True)
            rospy.loginfo(f"Head camera save dir: {self.head_cam_base_dir}")

        self._setup_publishers()
        self._setup_subscribers()

        self.left_joint_names = [f"llink{i}" for i in range(1, 8)]
        self.right_joint_names = [f"rlink{i}" for i in range(1, 8)]

        rospy.loginfo('Isaac Sim ROS bridge initialized')

    @staticmethod
    def _reset_path_tracing_accumulation():
        """Reset PT history so one sparse render represents the current state."""
        if renderer_config.path_tracing:
            omni.usd.get_context().reset_renderer_accumulation()

    def _warm_up_environment(self):
        """Stabilize physics while limiting expensive Path Tracing renders."""
        render_frames = (
            renderer_config.path_tracing_warmup_frames
            if renderer_config.path_tracing else 60)
        for _ in range(60 - render_frames):
            self.env.world.step(render=False)
        for _ in range(render_frames):
            self._reset_path_tracing_accumulation()
            self.env.world.step(render=True)

    def _camera_frame_counters(self):
        """Return each camera's completed rendering-frame counter."""
        return {
            camera.name: camera.get_current_frame().get('rendering_frame')
            for camera in self.env.cameras
        }

    def _verify_camera_advance(self, before):
        """Fail if a requested sparse render did not update every camera."""
        for camera in self.env.cameras:
            previous = before.get(camera.name)
            current = camera.get_current_frame().get('rendering_frame')
            if (previous is None or current is None
                    or int(current) <= int(previous)):
                raise SparseRenderError(
                    f'Camera {camera.name} did not advance across sparse '
                    f'render: before={previous}, after={current}')

    # ------------------------------------------------------------------
    # ROS setup
    # ------------------------------------------------------------------

    def _setup_publishers(self):
        """Create ROS publishers for images, joint states and control signals."""
        self.image_publishers = {}
        camera_cfg = self.config.get('cameras', {})
        for cam_name in camera_cfg:
            topic_name = CAMERA_NAME_TO_TOPIC.get(cam_name, cam_name)
            rgb_topic = f"/{topic_name}/color/image_raw"
            self.image_publishers[cam_name] = rospy.Publisher(
                rgb_topic, Image, queue_size=1)
            rospy.loginfo(f"Image publisher: {rgb_topic} ({cam_name})")

        self.joint_left_publisher = rospy.Publisher(
            '/puppet/joint_left', JointState, queue_size=1)
        self.joint_right_publisher = rospy.Publisher(
            '/puppet/joint_right', JointState, queue_size=1)

        self.env_reset_publisher = rospy.Publisher(
            '/env/reset', String, queue_size=1)
        self.chunk_done_publisher = rospy.Publisher(
            '/env/chunk_done', Int32, queue_size=1)

    def _setup_subscribers(self):
        """Create ROS subscribers for incoming arm joint commands."""
        self.joint_left_subscriber = rospy.Subscriber(
            '/master/joint_left',
            JointState,
            self._joint_left_callback,
            queue_size=100,
            buff_size=524288,
        )
        self.joint_right_subscriber = rospy.Subscriber(
            '/master/joint_right',
            JointState,
            self._joint_right_callback,
            queue_size=100,
            buff_size=524288,
        )

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup(self):
        """Release all ROS publishers, subscribers and the Isaac Sim environment."""
        try:
            rospy.loginfo('Cleaning up bridge resources ...')

            for cam_name, pub in self.image_publishers.items():
                try:
                    pub.unregister()
                except Exception as e:
                    rospy.logwarn(
                        f"Failed to close image publisher {cam_name}: {e}")

            for pub in (
                    self.joint_left_publisher,
                    self.joint_right_publisher,
                    self.chunk_done_publisher,
            ):
                try:
                    pub.unregister()
                except Exception as e:
                    rospy.logwarn(f"Failed to close joint publisher: {e}")

            if hasattr(self, 'env_reset_publisher'):
                try:
                    self.env_reset_publisher.unregister()
                except Exception as e:
                    rospy.logwarn(f"Failed to close reset publisher: {e}")

            for attr in (
                    'joint_left_subscriber',
                    'joint_right_subscriber',
            ):
                if hasattr(self, attr):
                    try:
                        getattr(self, attr).unregister()
                    except Exception as e:
                        rospy.logwarn(
                            f"Failed to close subscriber {attr}: {e}")

            if hasattr(self, 'env') and self.env is not None:
                try:
                    if hasattr(self.env, 'cleanup'):
                        self.env.cleanup()
                except Exception as e:
                    rospy.logwarn(f"Failed to clean up Isaac Sim env: {e}")

            rospy.loginfo('Bridge cleanup complete')

        except Exception as e:
            rospy.logerr(f"Error during cleanup: {e}")
            rospy.logerr(traceback.format_exc())

    # ------------------------------------------------------------------
    # Publishing
    # ------------------------------------------------------------------

    @staticmethod
    def _ensure_uint8(image: np.ndarray) -> np.ndarray:
        """Convert an arbitrary image array to a contiguous ``uint8`` array."""
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = np.clip(image, 0, 255).astype(np.uint8)
        if not image.flags['C_CONTIGUOUS']:
            image = np.ascontiguousarray(image)
        return image

    def publish_images(self, obs, timestamp=None):
        """Publish RGB images from every configured camera."""
        if timestamp is None:
            timestamp = rospy.Time.now()

        camera_cfg = self.config.get('cameras', {})
        for cam_name in camera_cfg:
            rgb_key = camera_cfg[cam_name].get('name', cam_name)
            if rgb_key not in obs or obs[rgb_key] is None:
                continue
            try:
                rgb_image = self._ensure_uint8(obs[rgb_key].copy())
                ros_image = self.cv_bridge.cv2_to_imgmsg(rgb_image, 'rgb8')
                ros_image.header.frame_id = f"{cam_name}_optical_frame"
                ros_image.header.stamp = timestamp
                self.image_publishers[cam_name].publish(ros_image)
            except Exception as e:
                rospy.logwarn(f"Failed to publish image {cam_name}: {e}")
                rospy.logwarn(traceback.format_exc())

    def save_head_cam_image(self, obs):
        """Save the head-camera frame to disk when image saving is enabled."""
        if not self.save_images:
            return

        if self.head_cam_save_dir is None:
            self.current_episode = 0
            self.head_cam_save_dir = os.path.join(
                self.head_cam_base_dir,
                f"episode_{self.current_episode:03d}")  # noqa: E231
            os.makedirs(self.head_cam_save_dir, exist_ok=True)
            self.head_cam_frame_count = 0

        try:
            camera_cfg = self.config.get('cameras', {})
            head_cam_cfg = camera_cfg.get('head_cam', {})
            rgb_key = head_cam_cfg.get('name', 'head_cam')
            if rgb_key in obs and obs[rgb_key] is not None:
                rgb_image = self._ensure_uint8(obs[rgb_key].copy())
                bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
                filename = f"head_cam_{self.head_cam_frame_count:06d}.jpg"  # noqa: E231
                cv2.imwrite(
                    os.path.join(self.head_cam_save_dir, filename), bgr_image)
                self.head_cam_frame_count += 1
        except Exception as e:
            rospy.logwarn(f"Failed to save head_cam image: {e}")
            rospy.logwarn(traceback.format_exc())

    def _create_joint_state_msg(self, joint_names, dof_pos, timestamp,
                                frame_id):
        """Build a ``JointState`` message from a ``dof_pos`` dictionary.

        Args:
            joint_names: Names of joints to include, in publication order.
            dof_pos: Mapping from joint name to joint position (radians).
            timestamp: ROS timestamp to stamp the message with.
            frame_id: Frame ID to attach to the message header.

        Returns:
            A populated :class:`sensor_msgs.msg.JointState` instance.
        """
        joint_state = JointState()
        joint_state.header = Header()
        joint_state.header.stamp = timestamp
        joint_state.header.frame_id = frame_id
        joint_state.name = []
        joint_state.position = []
        joint_state.velocity = []
        joint_state.effort = []

        for joint_name in joint_names:
            if joint_name not in dof_pos:
                continue
            joint_state.name.append(joint_name)

            # Publish the gripper opening as (link7 - link8) * 0.1 / 0.07.
            if joint_name.endswith('link7'):
                link8_name = joint_name.replace('link7', 'link8')
                if link8_name in dof_pos:
                    pos = ((float(dof_pos[joint_name]) -
                            float(dof_pos[link8_name])) * 0.1 / 0.07)
                else:
                    pos = float(dof_pos[joint_name])
            else:
                pos = float(dof_pos[joint_name])

            joint_state.position.append(pos)
            joint_state.velocity.append(0.0)
            joint_state.effort.append(0.0)

        return joint_state

    def publish_joint_states(self, obs, timestamp=None):
        """Publish left- and right-arm joint states extracted from ``obs``."""
        try:
            if timestamp is None:
                timestamp = rospy.Time.now()

            robot_name = self.config.get('robot', 'piper')
            if robot_name not in obs or 'dof_pos' not in obs[robot_name]:
                return

            dof_pos = obs[robot_name]['dof_pos']
            left_msg = self._create_joint_state_msg(
                self.left_joint_names,
                dof_pos,
                timestamp,
                f"{robot_name}_left_base_link",
            )
            self.joint_left_publisher.publish(left_msg)

            right_msg = self._create_joint_state_msg(
                self.right_joint_names,
                dof_pos,
                timestamp,
                f"{robot_name}_right_base_link",
            )
            self.joint_right_publisher.publish(right_msg)

        except Exception as e:
            rospy.logwarn(f"Failed to publish joint states: {e}")
            rospy.logwarn(traceback.format_exc())

    def publish_chunk_done(self, chunk_id):
        """Notify the policy that a given action chunk has been fully executed."""
        msg = Int32()
        msg.data = int(chunk_id)
        self.chunk_done_publisher.publish(msg)

    # ------------------------------------------------------------------
    # Joint-state subscription
    # ------------------------------------------------------------------

    def _process_joint_callback(self, msg, arm_name, arm_key):
        """Decode an incoming joint command and buffer it by action index.

        Args:
            msg: Incoming :class:`sensor_msgs.msg.JointState` message.
            arm_name: Human-readable arm name used in log messages.
            arm_key: Dictionary key (``'left'`` or ``'right'``) used for buffering.
        """
        try:
            if len(msg.position) < 7:
                rospy.logwarn(f"{arm_name} joint count insufficient")
                return

            if not msg.header.frame_id:
                rospy.logwarn(f"{arm_name} message missing frame_id")
                return

            # ``frame_id`` carries "chunk_id:action_idx" because ROS1 overwrites
            # ``header.seq`` with its own auto-increment counter.
            parts = msg.header.frame_id.split(':')
            if len(parts) != 2:
                rospy.logwarn(f"{arm_name} unexpected frame_id format: "
                              f"{msg.header.frame_id}")
                return

            chunk_id = int(parts[0])
            action_idx = int(parts[1])
            if action_idx < 0 or action_idx >= self.chunk_size:
                rospy.logwarn(
                    f"{arm_name} action index {action_idx} out of range for "
                    f"chunk size {self.chunk_size}")
                return

            if self.current_chunk_id is None:
                self.current_chunk_id = chunk_id
                self.executed_chunk_actions = 0
                self.pending_joint_commands.clear()
                self.current_chunk_started_at = time.perf_counter()
            elif chunk_id != self.current_chunk_id:
                rospy.logwarn(
                    f"Ignoring {arm_name} command for chunk {chunk_id}; "  # noqa: E702
                    f"current active chunk is {self.current_chunk_id}")
                return

            joint_positions = np.zeros(8)
            joint_positions[:6] = msg.position[:6]

            # Inverse gripper conversion: link7 = published * 0.07 / 0.2.
            joint_positions[6] = msg.position[6] * 0.07 / 0.2
            joint_positions[7] = -joint_positions[6]

            action_commands = self.pending_joint_commands.setdefault(
                action_idx, {})
            action_commands[arm_key] = joint_positions.copy()
            self.command_event.set()
        except Exception as e:
            rospy.logwarn(f"Error processing {arm_name} joint state: {e}")
            rospy.logwarn(traceback.format_exc())

    def _joint_left_callback(self, msg):
        """ROS callback for left-arm joint commands."""
        self._process_joint_callback(msg, 'left arm', 'left')

    def _joint_right_callback(self, msg):
        """ROS callback for right-arm joint commands."""
        self._process_joint_callback(msg, 'right arm', 'right')

    # ------------------------------------------------------------------
    # Action application
    # ------------------------------------------------------------------

    def apply_received_joint_states(self):
        """Apply the next joint command from the active action chunk.

        Returns:
            A tuple ``(action_applied, chunk_completed, completed_chunk_id)``,
            where ``completed_chunk_id`` is the ID of the finished chunk or
            ``None`` when the chunk is still in progress.
        """
        try:
            if self.current_chunk_id is None:
                return False, False, None

            action_idx = self.executed_chunk_actions
            action_commands = self.pending_joint_commands.get(action_idx)
            if action_commands is None:
                return False, False, None

            left_positions = action_commands.get('left')
            right_positions = action_commands.get('right')
            if left_positions is None or right_positions is None:
                return False, False, None

            action = [
                ArticulationAction(joint_positions=left_positions),
                ArticulationAction(joint_positions=right_positions),
            ]
            try:
                self.env.robot.apply_action(action)
                render_this_step = should_render_action(
                    action_idx, self.render_interval)
                frames_before = (
                    self._camera_frame_counters()
                    if self.sparse_rendering and render_this_step else None)
                if render_this_step and renderer_config.path_tracing:
                    renderer_config.verify(
                        renderer_settings,
                        omni.usd.get_context().get_stage(),
                    )
                    self._reset_path_tracing_accumulation()
                self.env.world.step(render=render_this_step)
                if frames_before is not None:
                    self._verify_camera_advance(frames_before)
            except SparseRenderError:
                # Physics has already advanced, so retrying would duplicate
                # the action and corrupt the evaluation trajectory.
                raise
            except Exception as e:
                rospy.logwarn(f"Failed to apply joint action: {e}")
                rospy.logwarn(traceback.format_exc())
                return False, False, None

            del self.pending_joint_commands[action_idx]
            self.executed_chunk_actions += 1

            chunk_completed = self.executed_chunk_actions >= self.chunk_size
            completed_chunk_id = self.current_chunk_id if chunk_completed else None
            if chunk_completed:
                elapsed = time.perf_counter() - self.current_chunk_started_at
                step_rate = self.chunk_size / max(elapsed, 1e-9)
                rospy.loginfo(
                    f"Chunk {completed_chunk_id} executed {self.chunk_size} "
                    f"actions with {self.chunk_size // self.render_interval} "
                    f"renders in {elapsed:.3f}s "
                    f"({step_rate:.1f} steps/s)")
                self.pending_joint_commands.clear()
                self.current_chunk_id = None
                self.executed_chunk_actions = 0
                self.current_chunk_started_at = None

            return True, chunk_completed, completed_chunk_id

        except SparseRenderError:
            raise
        except Exception as e:
            rospy.logwarn(f"Error in apply_received_joint_states: {e}")
            rospy.logwarn(traceback.format_exc())
            return False, False, None

    # ------------------------------------------------------------------
    # Environment reset and task check
    # ------------------------------------------------------------------

    def _flush_joint_queues(self):
        """Drop any buffered joint commands and reset chunk bookkeeping."""
        self.pending_joint_commands.clear()
        self.current_chunk_id = None
        self.executed_chunk_actions = 0
        self.current_chunk_started_at = None
        self.command_event.clear()

    def _next_action_ready(self):
        """Return whether both arms of the next action are buffered."""
        if self.current_chunk_id is None:
            return False
        commands = self.pending_joint_commands.get(
            self.executed_chunk_actions, {})
        return commands.get('left') is not None and commands.get(
            'right') is not None

    def _pace_loop(self, action_applied=False):
        """Pace realtime mode or wait efficiently for a fast-mode command."""
        if self.rate is not None:
            self.rate.sleep()
            return

        if action_applied:
            return

        # Avoid a busy loop while the policy is performing inference. Clear
        # before checking the predicate so a racing callback wakes us.
        self.command_event.clear()
        if not self._next_action_ready():
            self.command_event.wait(timeout=0.1)

    def _needs_observation(self, action_applied, chunk_completed):
        """Return whether this iteration needs sensor collection."""
        if not self.sparse_rendering:
            return True
        return chunk_completed or (
            not action_applied and self.current_chunk_id is None)

    def reset_environment(self):
        """Reset the simulation environment and wait for it to stabilize."""
        try:
            rospy.loginfo('Resetting environment ...')
            self.env.reset()

            if self.save_images:
                self.current_episode += 1
                self.head_cam_save_dir = os.path.join(
                    self.head_cam_base_dir,
                    f"episode_{self.current_episode:03d}")  # noqa: E231
                os.makedirs(self.head_cam_save_dir, exist_ok=True)
                self.head_cam_frame_count = 0

            self._warm_up_environment()
            renderer_config.verify(
                renderer_settings,
                omni.usd.get_context().get_stage(),
            )

            rospy.loginfo('Environment reset complete')

            self.env.get_observation()

            reset_msg = String()
            reset_msg.data = 'environment_reset'
            self.env_reset_publisher.publish(reset_msg)

            self._flush_joint_queues()

        except Exception as e:
            rospy.logerr(f"Error resetting environment: {e}")
            rospy.logerr(traceback.format_exc())

    def check_task_completion(self):
        """Return ``True`` if the current task checker reports success."""
        try:
            if hasattr(self.env, 'task') and hasattr(self.env.task, 'checker'):
                return self.env.task.checker.check(self.env)
            return False
        except Exception as e:
            rospy.logwarn(f"Error checking task completion: {e}")
            return False

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def print_statistics(self, success_list, task_completion_steps):
        """Log episode-level evaluation statistics.

        Args:
            success_list: Boolean list of episode outcomes.
            task_completion_steps: Step counts of successfully completed episodes.
        """
        if not success_list:
            rospy.logwarn('No statistics to display')
            return

        total = len(success_list)
        successes = sum(success_list)
        rate = successes / total if total > 0 else 0.0

        rospy.loginfo('=' * 60)
        rospy.loginfo('Evaluation Statistics:')
        rospy.loginfo(f"  Total episodes : {total}")
        rospy.loginfo(f"  Successes      : {successes}")
        rospy.loginfo(f"  Failures       : {total - successes}")
        rospy.loginfo(
            f"  Success rate   : {rate:.4f} ({rate * 100:.2f}%)"  # noqa: E231
        )

        if task_completion_steps:
            mean_steps = np.mean(task_completion_steps)
            rospy.loginfo(f"  Mean steps     : {mean_steps:.2f}")  # noqa: E231
            if len(task_completion_steps) > 1:
                std_steps = np.std(task_completion_steps)
                rospy.loginfo(
                    f"  Std steps      : {std_steps:.2f}")  # noqa: E231

        rospy.loginfo('=' * 60)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self):
        """Run the evaluation loop until the episode budget is exhausted."""
        execution_mode = (
            f"realtime ({self.control_rate:g} Hz)"
            if self.realtime else "fast lockstep (no wall-clock rate limit)")
        rospy.loginfo(f"Starting evaluation: max_steps={self.max_steps}, "
                      f"num_episodes={self.num_episodes}, "
                      f"mode={execution_mode}, "
                      f"renderer={renderer_config.mode}, "
                      f"render_interval={self.render_interval}, "
                      f"path_tracing_spp="
                      f"{renderer_config.path_tracing_spp}")

        episode = 0
        step = 0

        success_list = []
        task_completion_steps = []
        statistics_printed = False

        while not rospy.is_shutdown() and sim_app.is_running():
            try:
                action_applied, chunk_completed, completed_chunk_id = (
                    self.apply_received_joint_states())
                needs_observation = self._needs_observation(
                    action_applied, chunk_completed)
                obs = self.env.get_observation() if needs_observation else None
                timestamp = None

                if action_applied:
                    if obs is not None:
                        self.save_head_cam_image(obs)
                    step += 1

                if chunk_completed:
                    if self.check_task_completion():
                        rospy.loginfo(
                            f"Episode {episode} succeeded, steps: {step}")
                        task_completion_steps.append(step)
                        success_list.append(True)

                        self.reset_environment()
                        episode += 1
                        step = 0

                        if episode >= self.num_episodes:
                            self.print_statistics(success_list,
                                                  task_completion_steps)
                            statistics_printed = True
                            break

                        self._pace_loop()
                        continue

                    if step >= self.max_steps:
                        msg = (
                            f"Episode {episode} failed: reached max steps {self.max_steps}"
                        )
                        rospy.logwarn(msg)
                        print(msg, flush=True)
                        success_list.append(False)

                        self.reset_environment()
                        episode += 1
                        step = 0

                        if episode >= self.num_episodes:
                            self.print_statistics(success_list,
                                                  task_completion_steps)
                            statistics_printed = True
                            break

                        self._pace_loop()
                        continue

                    timestamp = rospy.Time.now()
                    self.publish_images(obs, timestamp)
                    self.publish_joint_states(obs, timestamp)
                    self.publish_chunk_done(completed_chunk_id)

                if obs is not None and timestamp is None:
                    timestamp = rospy.Time.now()
                    self.publish_images(obs, timestamp)
                    self.publish_joint_states(obs, timestamp)

                self._pace_loop(action_applied=action_applied)

            except rospy.ROSInterruptException:
                rospy.loginfo('ROS interrupt received, exiting ...')
                break
            except SparseRenderError as e:
                rospy.logerr(f'Fatal sparse-render synchronization error: {e}')
                rospy.logerr(traceback.format_exc())
                raise
            except Exception as e:
                rospy.logerr(f"Error in main loop: {e}")
                rospy.logerr(traceback.format_exc())
                self._pace_loop()

        if success_list and not statistics_printed:
            rospy.loginfo('Printing statistics before exit:')
            self.print_statistics(success_list, task_completion_steps)

        rospy.loginfo('Main loop finished')


# ----------------------------------------------------------------------
# Top-level helpers
# ----------------------------------------------------------------------


def signal_handler(sig, frame):
    """Gracefully shut down ROS when a termination signal is received."""
    rospy.loginfo(f"Received signal {sig}, shutting down ...")
    if not rospy.is_shutdown():
        rospy.signal_shutdown('Signal received')


def cleanup_resources(bridge=None):
    """Clean up the bridge, ROS node and the Isaac Sim application."""
    rospy.loginfo('Cleaning up resources ...')

    if bridge is not None:
        try:
            bridge.cleanup()
        except Exception as e:
            rospy.logwarn(f"Unexpected error during bridge cleanup: {e}")

    try:
        if not rospy.is_shutdown():
            rospy.signal_shutdown('Program exit')
    except Exception as e:
        rospy.logwarn(f"Error shutting down ROS: {e}")

    try:
        if sim_app.is_running():
            sim_app.close()
    except Exception as e:
        rospy.logwarn(f"Error closing Isaac Sim: {e}")

    rospy.loginfo('Resource cleanup complete')


def setup_task_env_vars(config, env_vars):
    """Populate task-specific environment variables based on the config."""
    for cfg_key, env_var, default in env_vars:
        value = config.get(cfg_key, default)
        os.environ[env_var] = value
        rospy.loginfo(f"Set {env_var}={value}")


def normalize_eval_task_name(task_name):
    """Accept task names typed with spaces, dashes, or underscores."""
    return task_name.strip().lower().replace('-', '_').replace(' ', '_')


def main():
    """Parse CLI arguments and run the evaluation loop."""
    parser = argparse.ArgumentParser(
        description='Isaac Sim & ROS evaluation script')
    parser.add_argument(
        '--task',
        type=str,
        required=True,
        help='Evaluation task preset. Choices: '
        f"{', '.join(sorted(EVAL_TASK_PRESETS))}",
    )
    parser.add_argument(
        '--num-episodes',
        type=int,
        default=100,
        help='Number of episodes to run',
    )
    parser.add_argument(
        '--save-images',
        type=lambda x: str(x).lower() == 'true',
        default=False,
        help='Whether to save head_camera images',
    )
    parser.add_argument(
        '--chunk-size',
        type=int,
        default=32,
        help='Fixed number of actions in each VLA action chunk',
    )
    parser.add_argument(
        '--realtime',
        action='store_true',
        help='Pace actions against wall-clock time (disabled by default)',
    )
    parser.add_argument(
        '--control-rate',
        type=float,
        default=10.0,
        help='Action rate used only with --realtime (default: 10 Hz)',
    )
    parser.add_argument(
        '--render-interval',
        type=int,
        default=1,
        help=(
            'Render every Nth action. Values above 1 are supported only '
            'for fast headless Path Tracing; use the chunk size to render '
            'once at each policy boundary.'),
    )
    args = parser.parse_args()

    if args.control_rate <= 0:
        parser.error('--control-rate must be positive')
    try:
        validate_render_interval(
            args.chunk_size,
            args.render_interval,
            renderer_config.path_tracing,
            args.realtime,
            headless,
            args.save_images,
        )
    except ValueError as exc:
        parser.error(str(exc))

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    task_name = normalize_eval_task_name(args.task)
    if task_name not in EVAL_TASK_PRESETS:
        parser.error(f"Unknown task preset '{args.task}'. Choices: "
                     f"{', '.join(sorted(EVAL_TASK_PRESETS))}")

    preset = EVAL_TASK_PRESETS[task_name]
    env_name = preset['env']
    config_path = preset['config']
    max_steps = preset['max_steps']
    env_vars = preset['env_vars']
    rospy.loginfo(f"Using task preset: {task_name}")

    if not os.path.isabs(config_path):
        config_path = os.path.join(os.path.dirname(__file__), config_path)

    if not os.path.exists(config_path):
        rospy.logerr(f"Config file not found: {config_path}")
        sys.exit(1)

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        rospy.logerr(f"Failed to read config file: {e}")
        sys.exit(1)

    os.environ['TABLE_NAME'] = f"{env_name}_table"
    os.environ['BASE_NAME'] = f"base_{env_name}"
    rospy.loginfo(
        f"Environment: {env_name} -> TABLE_NAME={os.environ['TABLE_NAME']}, "
        f"BASE_NAME={os.environ['BASE_NAME']}")

    setup_task_env_vars(config, env_vars)

    bridge = None
    try:
        rospy.loginfo('Initializing Isaac Sim ROS bridge ...')
        bridge = IsaacSimROSBridge(
            config_path,
            max_steps=max_steps,
            num_episodes=args.num_episodes,
            save_images=args.save_images,
            chunk_size=args.chunk_size,
            realtime=args.realtime,
            control_rate=args.control_rate,
            render_interval=args.render_interval,
        )
        bridge.run()
    except KeyboardInterrupt:
        rospy.loginfo('Interrupted by user, exiting ...')
    except Exception as e:
        rospy.logerr(f"Unexpected error: {e}")
        rospy.logerr(traceback.format_exc())
    finally:
        cleanup_resources(bridge)


if __name__ == '__main__':
    main()
