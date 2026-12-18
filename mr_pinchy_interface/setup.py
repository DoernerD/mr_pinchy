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
    description='TODO: Package description',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'bluerov2_keyboard_teleop = mr_pinchy_interface.bluerov2_keyboard_teleop:main',
            'bluerov2_wp_ctrl = mr_pinchy_interface.bluerov2_wp_ctrl:main',
            'brov_ctrl_twist_simple = mr_pinchy_interface.brov_ctrl_twist_simple:main',
            'bluerov2_vel_rc = mr_pinchy_interface.bluerov2_vel_rc:main',
            'brov_odom_ekf = mr_pinchy_interface.brov_odom_ekf:main',
            'sonar_filter = mr_pinchy_interface.sonar_filter:main',
            'bluerov2_hitl = mr_pinchy_interface.bluerov2_hitl:main',
            'joy_udp_bridge = mr_pinchy_interface.joy_udp_bridge:main',
            'tank_viz = mr_pinchy_interface.tank_viz:main',
            'battery_alarm_node = mr_pinchy_interface.battery_alarm_node:main',
        ],
    },
)
