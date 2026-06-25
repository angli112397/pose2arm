cmake_minimum_required(VERSION 3.8)
project(pose2arm)

find_package(ament_cmake REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Development)
find_package(Eigen3 REQUIRED)

execute_process(
  COMMAND ${Python3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX') or '.so')"
  OUTPUT_VARIABLE PYTHON_EXTENSION_SUFFIX
  OUTPUT_STRIP_TRAILING_WHITESPACE
)

add_library(openarm_ik_cpp MODULE
  cpp/openarm_ik_cpp.cpp
)
target_include_directories(openarm_ik_cpp PRIVATE
  ${Python3_INCLUDE_DIRS}
)
target_link_libraries(openarm_ik_cpp PRIVATE Eigen3::Eigen ${Python3_LIBRARIES})
set_target_properties(openarm_ik_cpp PROPERTIES
  PREFIX ""
  SUFFIX "${PYTHON_EXTENSION_SUFFIX}"
)

install(TARGETS openarm_ik_cpp
  DESTINATION lib/${PROJECT_NAME}
)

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
