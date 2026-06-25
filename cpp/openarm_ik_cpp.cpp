#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace {

using Vec3 = Eigen::Vector3d;
using Vec7 = Eigen::Matrix<double, 7, 1>;
using Mat3 = Eigen::Matrix3d;

constexpr double kMaxElbowAngle = 140.0 * M_PI / 180.0;
constexpr double kLimitMargin = 15.0 * M_PI / 180.0;
const Vec7 kMaxJointStep = (Vec7() << 0.70, 0.70, 0.90, 0.90, 1.20, 1.20, 1.20).finished();

struct ArmMeta {
  Eigen::Matrix<double, 7, 3> origins;
  Eigen::Matrix<double, 7, 3> axes;
  Eigen::Matrix<double, 7, 2> limits;
  Vec7 home;
};

struct PoseTarget {
  Vec3 upper_dir;
  Vec3 forearm_dir;
  Vec3 wrist_dir;
  Vec3 arm_plane;
  double elbow_angle;
  Vec3 wrist_position;
};

Vec3 unit_or_zero(const Vec3& v) {
  const double n = v.norm();
  if (n < 1e-9) {
    return Vec3::Zero();
  }
  return v / n;
}

Vec3 cosine_residual(const Vec3& actual, const Vec3& target) {
  const double an = actual.norm();
  const double tn = target.norm();
  if (an < 1e-9 || tn < 1e-9) {
    return Vec3::Zero();
  }
  return actual / an - target / tn;
}

double angle_between(const Vec3& a, const Vec3& b) {
  const double an = a.norm();
  const double bn = b.norm();
  if (an < 1e-9 || bn < 1e-9) {
    return 0.0;
  }
  const double c = std::clamp(a.dot(b) / (an * bn), -1.0, 1.0);
  return std::acos(c);
}

Mat3 rotation_matrix(const Vec3& axis_in, double angle) {
  Vec3 axis = axis_in;
  const double n = axis.norm();
  if (n < 1e-12) {
    return Mat3::Identity();
  }
  axis /= n;
  const double x = axis.x();
  const double y = axis.y();
  const double z = axis.z();
  const double c = std::cos(angle);
  const double s = std::sin(angle);
  const double C = 1.0 - c;
  Mat3 R;
  R << c + x * x * C, x * y * C - z * s, x * z * C + y * s,
       y * x * C + z * s, c + y * y * C, y * z * C - x * s,
       z * x * C - y * s, z * y * C + x * s, c + z * z * C;
  return R;
}

ArmMeta make_meta(const std::string& side) {
  ArmMeta m;
  if (side == "left") {
    m.origins << 0.0, 0.0625, 0.0,
                 0.0, 0.0600000000000001, 0.0,
                 0.0, 0.0, -0.0662500000000008,
                 0.0, 0.0, -0.15375,
                 0.0, 0.0, -0.0955000000000005,
                 0.0, 0.0, -0.120499999999998,
                 0.0, 0.0, 0.0;
    m.axes << 0.0, 1.0, 0.0,
              -1.0, 0.0, 0.0,
              0.0, 0.0, -1.0,
              0.0, -1.0, 0.0,
              0.0, 0.0, -1.0,
              0.0, -1.0, 0.0,
              1.0, 0.0, 0.0;
    m.limits << -3.4907, 1.3963,
                -3.3161, 0.17453,
                -1.5708, 1.5708,
                0.0, 2.4435,
                -1.5708, 1.5708,
                -0.7854, 0.7854,
                -0.7854, 0.7854;
    m.home << 0.0, -0.6, 0.0, 0.9, 0.0, 0.0, 0.0;
  } else {
    m.origins << 0.0, -0.0625, 0.0,
                 0.0, -0.0600000000000001, 0.0,
                 0.0, 0.0, -0.0662500000000008,
                 0.0, 0.0, -0.15375,
                 0.0, 0.0, -0.0955000000000005,
                 0.0, 0.0, -0.120499999999998,
                 0.0, 0.0, 0.0;
    m.axes << 0.0, -1.0, 0.0,
              -1.0, 0.0, 0.0,
              0.0, 0.0, -1.0,
              0.0, -1.0, 0.0,
              0.0, 0.0, -1.0,
              0.0, 1.0, 0.0,
              1.0, 0.0, 0.0;
    m.limits << -1.3963, 3.4907,
                -0.17453, 3.3161,
                -1.5708, 1.5708,
                0.0, 2.4435,
                -1.5708, 1.5708,
                -0.7854, 0.7854,
                -0.7854, 0.7854;
    m.home << 0.0, 0.6, 0.0, 0.9, 0.0, 0.0, 0.0;
  }
  return m;
}

void forward_points(const ArmMeta& meta, const Vec7& q, Vec3& elbow, Vec3& tool,
                    Vec3& upper, Vec3& forearm, Vec3& wrist, Vec3& plane,
                    double& elbow_angle) {
  Vec3 p = Vec3::Zero();
  Mat3 R = Mat3::Identity();
  Vec3 joint_pos[7];
  for (int i = 0; i < 7; ++i) {
    p += R * meta.origins.row(i).transpose();
    joint_pos[i] = p;
    R = R * rotation_matrix(meta.axes.row(i).transpose(), q(i));
  }
  p += R * Vec3(0.0205, 0.0, 0.0);
  elbow = joint_pos[3];
  tool = p;
  upper = elbow;
  forearm = tool - elbow;
  wrist = tool;
  plane = upper.cross(forearm);
  elbow_angle = angle_between(-upper, forearm);
}

Eigen::VectorXd residual(const ArmMeta& meta, const PoseTarget& target, const Vec7& seed,
                         const Vec7& q) {
  Vec3 elbow, tool, upper, forearm, wrist, plane;
  double elbow_angle = 0.0;
  forward_points(meta, q, elbow, tool, upper, forearm, wrist, plane, elbow_angle);

  const double target_elbow = std::min(target.elbow_angle, kMaxElbowAngle);
  Eigen::VectorXd r(53);
  int k = 0;
  auto add3 = [&](double weight, const Vec3& v) {
    r.segment<3>(k) = std::sqrt(weight) * v;
    k += 3;
  };
  add3(20.0, cosine_residual(upper, target.upper_dir));
  add3(30.0, cosine_residual(forearm, target.forearm_dir));
  add3(5.0, cosine_residual(wrist, target.wrist_dir));
  add3(2.0, tool - target.wrist_position);
  add3(10.0, cosine_residual(plane, target.arm_plane));
  r(k++) = std::sqrt(8.0) * (elbow_angle - target_elbow);
  r.segment<7>(k) = (q - seed); k += 7;
  for (int i = 0; i < 7; ++i) {
    r(k++) = std::sqrt(4.0) * std::max(0.0, std::abs(q(i) - seed(i)) - kMaxJointStep(i)) / kMaxJointStep(i);
  }
  r.segment<2>(k) = std::sqrt(1.2) * (q.segment<2>(0) - meta.home.segment<2>(0)); k += 2;
  r.segment<7>(k) = std::sqrt(0.05) * (q - meta.home); k += 7;
  for (int i = 0; i < 7; ++i) {
    const double lower_margin = q(i) - meta.limits(i, 0);
    r(k++) = std::sqrt(6.0) * std::max(0.0, kLimitMargin - lower_margin) / kLimitMargin;
  }
  for (int i = 0; i < 7; ++i) {
    const double upper_margin = meta.limits(i, 1) - q(i);
    r(k++) = std::sqrt(6.0) * std::max(0.0, kLimitMargin - upper_margin) / kLimitMargin;
  }
  return r;
}

void clamp_to_limits(const ArmMeta& meta, Vec7& q) {
  for (int i = 0; i < 7; ++i) {
    q(i) = std::clamp(q(i), meta.limits(i, 0), meta.limits(i, 1));
  }
}

Vec7 solve_lm(const ArmMeta& meta, const PoseTarget& target, Vec7 seed, int max_nfev) {
  clamp_to_limits(meta, seed);
  Vec7 q = seed;
  double lambda = 1e-3;
  Eigen::VectorXd r = residual(meta, target, seed, q);
  double cost = r.squaredNorm();

  for (int iter = 0; iter < max_nfev; ++iter) {
    Eigen::Matrix<double, Eigen::Dynamic, 7> J(r.size(), 7);
    const double eps = 1e-6;
    for (int j = 0; j < 7; ++j) {
      Vec7 qp = q;
      qp(j) += eps;
      clamp_to_limits(meta, qp);
      J.col(j) = (residual(meta, target, seed, qp) - r) / eps;
    }
    Eigen::Matrix<double, 7, 7> H = J.transpose() * J;
    H.diagonal().array() += lambda;
    Vec7 g = J.transpose() * r;
    Vec7 dq = -H.ldlt().solve(g);
    if (!dq.allFinite() || dq.norm() < 1e-5) {
      break;
    }
    Vec7 candidate = q + dq;
    clamp_to_limits(meta, candidate);
    Eigen::VectorXd rc = residual(meta, target, seed, candidate);
    const double candidate_cost = rc.squaredNorm();
    if (candidate_cost < cost) {
      q = candidate;
      r = rc;
      cost = candidate_cost;
      lambda = std::max(1e-6, lambda * 0.5);
      if (dq.norm() < 1e-4) {
        break;
      }
    } else {
      lambda = std::min(1e6, lambda * 4.0);
    }
  }
  return q;
}

bool parse_vec(PyObject* obj, double* out, int n) {
  PyObject* seq = PySequence_Fast(obj, "expected a sequence");
  if (!seq) {
    return false;
  }
  if (PySequence_Fast_GET_SIZE(seq) != n) {
    PyErr_SetString(PyExc_ValueError, "sequence has wrong length");
    Py_DECREF(seq);
    return false;
  }
  for (int i = 0; i < n; ++i) {
    PyObject* item = PySequence_Fast_GET_ITEM(seq, i);
    out[i] = PyFloat_AsDouble(item);
    if (PyErr_Occurred()) {
      Py_DECREF(seq);
      return false;
    }
  }
  Py_DECREF(seq);
  return true;
}

PyObject* py_solve_pose_likeness(PyObject*, PyObject* args, PyObject* kwargs) {
  const char* side_c = nullptr;
  PyObject* upper_obj = nullptr;
  PyObject* forearm_obj = nullptr;
  PyObject* wrist_dir_obj = nullptr;
  PyObject* arm_plane_obj = nullptr;
  double elbow_angle = 0.0;
  PyObject* wrist_pos_obj = nullptr;
  PyObject* seed_obj = nullptr;
  int max_nfev = 20;
  static const char* kwlist[] = {
      "side", "upper_dir", "forearm_dir", "wrist_dir", "arm_plane",
      "elbow_angle", "wrist_position", "seed", "max_nfev", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "sOOOOdO|Oi", const_cast<char**>(kwlist),
                                   &side_c, &upper_obj, &forearm_obj, &wrist_dir_obj,
                                   &arm_plane_obj, &elbow_angle, &wrist_pos_obj,
                                   &seed_obj, &max_nfev)) {
    return nullptr;
  }
  PoseTarget target;
  if (!parse_vec(upper_obj, target.upper_dir.data(), 3) ||
      !parse_vec(forearm_obj, target.forearm_dir.data(), 3) ||
      !parse_vec(wrist_dir_obj, target.wrist_dir.data(), 3) ||
      !parse_vec(arm_plane_obj, target.arm_plane.data(), 3) ||
      !parse_vec(wrist_pos_obj, target.wrist_position.data(), 3)) {
    return nullptr;
  }
  target.elbow_angle = elbow_angle;
  ArmMeta meta = make_meta(side_c ? std::string(side_c) : "right");
  Vec7 seed = meta.home;
  if (seed_obj && seed_obj != Py_None) {
    if (!parse_vec(seed_obj, seed.data(), 7)) {
      return nullptr;
    }
  }
  Vec7 q;
  Py_BEGIN_ALLOW_THREADS
  q = solve_lm(meta, target, seed, max_nfev);
  Py_END_ALLOW_THREADS
  PyObject* out = PyList_New(7);
  for (int i = 0; i < 7; ++i) {
    PyList_SET_ITEM(out, i, PyFloat_FromDouble(q(i)));
  }
  return out;
}

PyMethodDef methods[] = {
    {"solve_pose_likeness", reinterpret_cast<PyCFunction>(py_solve_pose_likeness),
     METH_VARARGS | METH_KEYWORDS, "Solve one OpenArm pose-likeness IK target."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "openarm_ik_cpp",
    "C++ OpenArm IK core.",
    -1,
    methods,
};

}  // namespace

PyMODINIT_FUNC PyInit_openarm_ik_cpp() {
  return PyModule_Create(&module);
}
