import glob
import os

from setuptools import setup

package_name = "rag_slam"


def _world_files() -> list[str]:
    """Return the (possibly empty) list of repo-root world files.

    The world lives at ``<repo>/gazebo/worlds/`` (one level above
    ``ros2_ws/``). We probe two candidate locations because ``colcon``
    invokes ``setup.py`` from the package directory but the test suite
    runs from the repo root.

    Both ``*.sdf`` (Modern Gazebo / ROS 2 Jazzy) and ``*.world``
    (Gazebo Classic legacy) are picked up so existing custom worlds
    still install during the migration window.
    """
    candidates = [
        os.path.join("..", "..", "..", "gazebo", "worlds"),  # from package dir
        os.path.join("gazebo", "worlds"),                    # from repo root
    ]
    for c in candidates:
        if os.path.isdir(c):
            files: list[str] = []
            for ext in ("*.sdf", "*.world"):
                files.extend(glob.glob(os.path.join(c, ext)))
            return sorted(files)
    return []


def _rviz_files() -> list[str]:
    candidates = [
        os.path.join("..", "..", "..", "rviz"),
        "rviz",
    ]
    for c in candidates:
        if os.path.isdir(c):
            return sorted(
                p for p in glob.glob(os.path.join(c, "*"))
                if os.path.isfile(p)
            )
    return []


setup(
    name=package_name,
    version="0.0.5",
    packages=[package_name, package_name + ".scripts",
              package_name + ".embedders"],
    data_files=[
        ("share/ament_index/resource_index/packages",
            ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        # Launch files.
        (os.path.join("share", package_name, "launch"),
            sorted(glob.glob(os.path.join("launch", "*.launch.py")))),
        # Gazebo worlds — copied into the package share dir so
        # FindPackageShare can locate them at runtime.
        (os.path.join("share", package_name, "gazebo", "worlds"),
            _world_files()),
        # RViz configs.
        (os.path.join("share", package_name, "rviz"),
            _rviz_files()),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ragSlam authors",
    maintainer_email="noreply@example.com",
    description="SLAM expressed as queries against a RAG database.",
    license="TBD",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "rag_slam_node = rag_slam.rag_slam_node:main",
            "rag_slam_teleop_loop = rag_slam.scripts.teleop_loop:main",
        ],
    },
)
