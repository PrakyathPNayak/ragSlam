from setuptools import setup

package_name = "rag_slam"

setup(
    name=package_name,
    version="0.0.1",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages",
            ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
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
        ],
    },
)
