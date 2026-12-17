import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'mr_pinchy_interface'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (
            os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py'),
        ),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*.urdf.xacro')),
        (os.path.join('share', package_name, 'urdf', 'bluerov2_heavy', 'meshes'),
            glob('urdf/bluerov2_heavy/meshes/*.obj') +
            glob('urdf/bluerov2_heavy/meshes/*.mtl') +
            glob('urdf/bluerov2_heavy/meshes/*.dae')),
        (os.path.join('share', package_name, 'urdf', 'watertank_description', 'urdf'), glob('urdf/watertank_description/urdf/*.urdf.xacro')),
        (os.path.join('share', package_name, 'urdf', 'watertank_description', 'mesh'), glob('urdf/watertank_description/mesh/*.dae')),
        (os.path.join('share', package_name, 'urdf', 'watertank_description', 'robots'), glob('urdf/watertank_description/robots/*.urdf.xacro')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='nacho',
    maintainer_email='ignaciotorroba@hotmail.com',
    description='Control, estimation, sonar filtering and bag tools for the mr_pinchy BlueROV2.',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            # control
            'low_level_twist_controller = mr_pinchy_interface.control.low_level_twist_controller:main',
            'brov_ctrl_waypoint_twist = mr_pinchy_interface.control.waypoint_mpc:main',
            'trajectory_tracker = mr_pinchy_interface.control.trajectory_tracker:main',
            'stick_step_test = mr_pinchy_interface.control.stick_step_test:main',
            # estimation
            'dvl_ahrs_bridge = mr_pinchy_interface.estimation.dvl_ahrs_bridge:main',
            'mocap_bridge = mr_pinchy_interface.estimation.mocap_bridge:main',
            'brov_odom_ekf = mr_pinchy_interface.estimation.mocap_ekf:main',
            # sonar, safety filter
            'sonar_filter = mr_pinchy_interface.sonar.sonar_filter:main',
            'safety_filter = mr_pinchy_interface.safety.safety_filter:main',
            # bag tools
            'check_bag = mr_pinchy_interface.bag_tools.check_bag:main',
            'bag_video = mr_pinchy_interface.bag_tools.bag_video:main',
            'bag_cut = mr_pinchy_interface.bag_tools.bag_cut:main',
            'bag_report = mr_pinchy_interface.bag_tools.bag_report:main',
            'bag_viz = mr_pinchy_interface.bag_tools.bag_viz:main',
            'track_report = mr_pinchy_interface.bag_tools.track_report:main',
            'step_fit = mr_pinchy_interface.bag_tools.step_fit:main',
            'marker_recolor = mr_pinchy_interface.bag_tools.marker_recolor:main',
            # figures
            'overlay_rviz = mr_pinchy_interface.figures.overlay_rviz:main',
        ],
    },
)
