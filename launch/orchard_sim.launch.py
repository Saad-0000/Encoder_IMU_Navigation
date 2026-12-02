"""Custom ROS 2 launch file for loading friction-variant orchard SDF worlds with Clearpath Husky.

Stock `clearpath_gz/launch/simulation.launch.py` restricts its `world` argument to a fixed
list of built-in world names. This launch file loads any custom `world_file` SDF directly
in Gazebo while reusing Clearpath's `robot_spawn.launch.py` and resource paths.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


ARGUMENTS = [
    DeclareLaunchArgument(
        "world_file",
        default_value=os.path.join(os.getcwd(), "worlds", "orchard_mu090.sdf"),
        description="Absolute path to the custom orchard SDF world file.",
    ),
    DeclareLaunchArgument(
        "world_name",
        default_value="orchard",
        description="SDF <world name=...> used by robot_spawn.launch.py.",
    ),
    DeclareLaunchArgument(
        "rviz",
        default_value="false",
        choices=["true", "false"],
        description="Start RViz.",
    ),
    DeclareLaunchArgument(
        "headless",
        default_value="false",
        choices=["true", "false"],
        description="Run Gazebo server only, without GUI.",
    ),
    DeclareLaunchArgument(
        "setup_path",
        default_value=[EnvironmentVariable("HOME"), "/clearpath/"],
        description="Clearpath setup path.",
    ),
    DeclareLaunchArgument(
        "use_sim_time",
        default_value="true",
        choices=["true", "false"],
        description="Use simulation clock.",
    ),
    DeclareLaunchArgument("x", default_value="0.0", description="Spawn X (m)."),
    DeclareLaunchArgument("y", default_value="-1.5", description="Spawn Y (m)."),
    DeclareLaunchArgument("z", default_value="0.3", description="Spawn Z (m)."),
    DeclareLaunchArgument("yaw", default_value="0.0", description="Spawn yaw (rad)."),
]


def _launch_gz_sim(context, *args, **kwargs):
    pkg_clearpath_gz = get_package_share_directory("clearpath_gz")
    pkg_ros_gz_sim = get_package_share_directory("ros_gz_sim")

    gz_sim_launch = PathJoinSubstitution([pkg_ros_gz_sim, "launch", "gz_sim.launch.py"])
    world_file = LaunchConfiguration("world_file").perform(context)
    headless = LaunchConfiguration("headless").perform(context)
    gui_config = os.path.join(pkg_clearpath_gz, "config", "gui.config")

    if headless == "true":
        mode_option = " -s --headless-rendering"
    else:
        mode_option = f" --gui-config {gui_config}"

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([gz_sim_launch]),
        launch_arguments=[
            ("gz_args", f"{world_file} -r -v 4{mode_option}"),
        ],
    )
    return [gz_sim]


def _sanitize_snap_env() -> None:
    """Remove Snap-injected GTK/locale env vars that break `gz sim gui` on Ubuntu 24.04.

    When launched from a Snap-packaged IDE/terminal (e.g. VS Code), variables like
    `GTK_PATH=/snap/code/...` pull Snap's core20 `libpthread.so.0` into Gazebo GUI,
    causing an immediate symbol lookup error (`__libc_pthread_init`) that kills both
    the GUI and server.
    """
    snap_polluted_keys = (
        "GTK_PATH",
        "GTK_EXE_PREFIX",
        "GTK_IM_MODULE_FILE",
        "GDK_PIXBUF_MODULE_FILE",
        "GDK_PIXBUF_MODULEDIR",
        "GIO_MODULE_DIR",
        "GSETTINGS_SCHEMA_DIR",
        "LOCPATH",
    )
    for key in snap_polluted_keys:
        val = os.environ.get(key, "")
        if "/snap/" in val:
            os.environ.pop(key, None)

    for key in list(os.environ.keys()):
        if key == "SNAP" or key.startswith("SNAP_"):
            os.environ.pop(key, None)

    for key in ("XDG_DATA_DIRS", "XDG_CONFIG_DIRS"):
        orig_key = f"{key}_VSCODE_SNAP_ORIG"
        if orig_key in os.environ:
            os.environ[key] = os.environ[orig_key]


def generate_launch_description():
    _sanitize_snap_env()
    pkg_clearpath_gz = get_package_share_directory("clearpath_gz")
    packages_paths = [
        os.path.join(p, "share")
        for p in os.getenv("AMENT_PREFIX_PATH", "").split(":")
        if p
    ]

    gz_sim_resource_path = SetEnvironmentVariable(
        name="GZ_SIM_RESOURCE_PATH",
        value=":".join(
            [
                os.path.join(pkg_clearpath_gz, "worlds"),
                os.path.join(pkg_clearpath_gz, "meshes"),
                *packages_paths,
            ]
        ),
    )

    clock_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="clock_bridge",
        output="screen",
        arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"],
    )

    robot_spawn = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [PathJoinSubstitution([pkg_clearpath_gz, "launch", "robot_spawn.launch.py"])]
        ),
        launch_arguments=[
            ("use_sim_time", LaunchConfiguration("use_sim_time")),
            ("setup_path", LaunchConfiguration("setup_path")),
            ("world", LaunchConfiguration("world_name")),
            ("rviz", LaunchConfiguration("rviz")),
            ("x", LaunchConfiguration("x")),
            ("y", LaunchConfiguration("y")),
            ("z", LaunchConfiguration("z")),
            ("yaw", LaunchConfiguration("yaw")),
        ],
    )

    ld = LaunchDescription(ARGUMENTS)
    ld.add_action(gz_sim_resource_path)
    ld.add_action(OpaqueFunction(function=_launch_gz_sim))
    ld.add_action(clock_bridge)
    ld.add_action(robot_spawn)
    return ld
