cmake_minimum_required(VERSION 3.8)
project(pose2arm)

find_package(ament_cmake REQUIRED)

install(DIRECTORY gazebo_openarm
  DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
)

install(PROGRAMS
  scripts/view_pose_and_frame.py
  DESTINATION lib/${PROJECT_NAME}
)

install(FILES
  extract_pose.py
  ik_solver.py
  openarm_common.py
  openarm_live.py
  pose_constants.py
  retarget.py
  smoothing.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
