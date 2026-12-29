// pybind11 wrapper around Ross Hartley's contact-aided invariant EKF (third_party/inekf_src/invariant-ekf, BSD-3-Clause).
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include "InEKF.h"
namespace py = pybind11;
using namespace inekf;

struct Filter {
    InEKF f;
    static RobotState mk_state(const Eigen::Matrix3d& R0, const Eigen::Vector3d& v0, const Eigen::Vector3d& p0, const Eigen::Vector3d& bg0, const Eigen::Vector3d& ba0) {
        RobotState s; s.setRotation(R0); s.setVelocity(v0); s.setPosition(p0); s.setGyroscopeBias(bg0); s.setAccelerometerBias(ba0); return s; }
    static NoiseParams mk_noise(double gyro, double acc, double bg, double ba, double contact) {
        NoiseParams n; n.setGyroscopeNoise(gyro); n.setAccelerometerNoise(acc); n.setGyroscopeBiasNoise(bg); n.setAccelerometerBiasNoise(ba); n.setContactNoise(contact); return n; }
    Filter(const Eigen::Matrix3d& R0, const Eigen::Vector3d& v0, const Eigen::Vector3d& p0, const Eigen::Vector3d& bg0, const Eigen::Vector3d& ba0,
           double gyro, double acc, double bg, double ba, double contact) : f(mk_state(R0, v0, p0, bg0, ba0), mk_noise(gyro, acc, bg, ba, contact)) {}
    void propagate(const Eigen::Matrix<double, 6, 1>& imu, double dt) { f.Propagate(imu, dt); }
    void set_acc_noise(double sd) { NoiseParams n = f.getNoiseParams(); n.setAccelerometerNoise(sd); f.setNoiseParams(n); }
    void set_contacts(const std::vector<std::pair<int, bool>>& c) { f.setContacts(c); }
    // each item: (contact id, foot position in the IMU/body frame, position std in m)
    void correct(const std::vector<std::tuple<int, Eigen::Vector3d, double>>& items) {
        vectorKinematics ks;
        for (auto& it : items) {
            Eigen::Matrix4d pose = Eigen::Matrix4d::Identity(); pose.block<3, 1>(0, 3) = std::get<1>(it);
            Eigen::Matrix<double, 6, 6> cov = Eigen::Matrix<double, 6, 6>::Identity() * 1e-4; double s = std::get<2>(it); cov.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * s * s;
            ks.push_back(Kinematics(std::get<0>(it), pose, cov));
        }
        f.CorrectKinematics(ks);
    }
    Eigen::Matrix3d R() { return f.getState().getRotation(); }
    Eigen::Vector3d v() { return f.getState().getVelocity(); }
    Eigen::Vector3d p() { return f.getState().getPosition(); }
    Eigen::Vector3d bg() { return f.getState().getGyroscopeBias(); }
    Eigen::Vector3d ba() { return f.getState().getAccelerometerBias(); }
};

PYBIND11_MODULE(_inekf, m) {
    py::class_<Filter>(m, "Filter")
        .def(py::init<Eigen::Matrix3d, Eigen::Vector3d, Eigen::Vector3d, Eigen::Vector3d, Eigen::Vector3d, double, double, double, double, double>())
        .def("propagate", &Filter::propagate).def("set_contacts", &Filter::set_contacts).def("set_acc_noise", &Filter::set_acc_noise).def("correct", &Filter::correct)
        .def_property_readonly("R", &Filter::R).def_property_readonly("v", &Filter::v).def_property_readonly("p", &Filter::p)
        .def_property_readonly("bg", &Filter::bg).def_property_readonly("ba", &Filter::ba);
}
