from glob import glob
import os

from setuptools import setup, find_packages

package_name = 'manus_l20_controller'
config_files = glob('config/**/*.yaml', recursive=True)

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ] + [
        (
            os.path.join('share', package_name, os.path.dirname(config_path)),
            [config_path],
        )
        for config_path in config_files
    ],
    install_requires=[
        'setuptools',
        'numpy>=1.24.0',
    ],
    zip_safe=True,
    maintainer='hzz',
    maintainer_email='13192968038@qq.com',
    description='MANUS glove to LinkerHand L20 controller nodes',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'manus_l20_controller = manus_l20_controller.manus_l20_controller_node:main',
            'manus_l20_mujoco_sim = manus_l20_controller.manus_l20_mujoco_sim:main',
            'l20_sdk_command_adapter = manus_l20_controller.l20_sdk_command_adapter:main',
        ],
    },
)
