"""Spawn the simplified dual OpenArm arms in Gazebo Ignition/gz."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share_dir = get_package_share_directory("pose2arm")
    xacro_path = os.path.join(share_dir, "gazebo_openarm", "urdf", "openarm_dual_arm_gazebo.urdf.xacro")
    default_world = os.path.join(share_dir, "gazebo_openarm", "worlds", "empty.sdf")

    gui = LaunchConfiguration("gui")
    world = LaunchConfiguration("world")
    robot_description = ParameterValue(Command(["xacro ", xacro_path]), value_type=str)

    gz_sim_gui = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")),
        launch_arguments={"gz_args": ["-r ", world], "on_exit_shutdown": "True"}.items(),
        condition=IfCondition(gui))

    gz_sim_headless = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")),
        launch_arguments={"gz_args": ["-r -s ", world], "on_exit_shutdown": "True"}.items(),
        condition=UnlessCondition(gui))

    robot_state_publisher_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[{"robot_description": robot_description, "use_sim_time": True}],
    )

    spawn_robot = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=["-topic", "robot_description", "-name", "openarm_dual_arm", "-z", "0.02"],
        output="screen",
    )

    joint_state_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["joint_state_broadcaster"],
        output="screen",
    )

    right_forward_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["right_forward_position_controller"],
        output="screen",
    )

    left_forward_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["left_forward_position_controller"],
        output="screen",
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("gui", default_value="true", description="Run Gazebo with the GUI"),
            DeclareLaunchArgument("world", default_value=default_world, description="Gazebo world SDF"),
            gz_sim_gui,
            gz_sim_headless,
            robot_state_publisher_node,
            spawn_robot,
            joint_state_broadcaster_spawner,
            right_forward_controller_spawner,
            left_forward_controller_spawner,
        ]
    )
