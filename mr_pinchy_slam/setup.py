import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'mr_pinchy_slam'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='shaohang',
    maintainer_email='shaohang@kth.se',
    description='Sonar + DVL + IMU localization and mapping for mr_pinchy.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'eval_odom_vs_mocap = mr_pinchy_slam.eval_odom_vs_mocap:main',
        ],
    },
)
