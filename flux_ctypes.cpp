// g++ -fPIC -shared -o flux_ctypes.so flux_ctypes.cpp
// using ctypes

#include <float.h>
#include <iostream>
#include <math.h>
#include <cmath>
#include <Eigen/Dense>
#include <random>

using Eigen::Matrix4d;
using Eigen::Vector4d;
using Eigen::Vector3d;
using Eigen::Vector2d;
using std::cout;
using std::endl;

const double c_light = 2.998e8;
const double PI = atan(1.0)*4;
const double meter_by_mev = 1.973319576e-13;
const double massofpi = 139.57;
const double massofpi0 = 134.98;
const double massofeta = 547.862;
const double massofp = 938.27;
const double massofn = 939.56;


std::random_device rd;
std::mt19937 gen(rd());

double random_normal(double mu=0.0, double sigma=1.0) {
    std::normal_distribution<double> distribution(mu, sigma);
    return distribution(gen);
}

double random_uniform(double min_value=0.0, double max_value=1.0) {
    std::uniform_real_distribution<double> distribution(min_value, max_value);
    return distribution(gen);
}

double random_exp(double beta=1.0) {
    double scale = 1 / beta;
    std::exponential_distribution<double> distribution(scale);
    return distribution(gen);
}

struct List {
    int size;
    double* values; // values is longer than size, some elements are not needed
};

struct PyObject {
    List time;
    List energy;
    List weight;
};

double t_dm_kinematics (double a, double b, double c, int root) {
    if (pow(b,2) - 4 * a * c < 0) return -1.0;
    double t_dm = (-b + root * sqrt(pow(b,2) - 4*a*c)) / (2*a);
    return t_dm;
}

Vector3d polar_to_cartesian(Vector2d r) {
    double cx = sqrt(1 - pow(r[1], 2)) * cos(r[0]);
    double cy = sqrt(1 - pow(r[1], 2)) * sin(r[0]);
    double cz = r[1];
    Vector3d cxyz(cx,cy,cz);
    return cxyz;
}

Vector4d lorentz_boost(Vector4d momentum, Vector3d v) {
    Vector3d n = v / sqrt(v.squaredNorm());
    double beta = sqrt(v.squaredNorm());
    double gamma = 1 / sqrt(1- pow(beta,2));

    Eigen::Matrix4d boost_mat;
    boost_mat << gamma, -gamma * beta * n[0], -gamma * beta * n[1], -gamma * beta * n[2],
            -gamma * beta * n[0], 1 + (gamma - 1) * n[0] * n[0], (gamma - 1) * n[0] * n[1], (gamma - 1) * n[0] * n[2],
            -gamma * beta * n[1], (gamma - 1) * n[1] * n[0], 1 + (gamma - 1) * n[1] * n[1], (gamma - 1) * n[1] * n[2],
            -gamma * beta * n[2], (gamma - 1) * n[2] * n[0], (gamma - 1) * n[2] * n[1], 1 + (gamma - 1) * n[2] * n[2];

    return boost_mat * momentum;
}


class Pi0 {
    public:
        double* time;
        double* energy;
        double* pi0_dist;
        int ticks; // the actual size of time, energy
        int pi0_dist_size; // the length of pi0_dist (the width is always 3)
        double dp_m, meson_mass, life_time, epsilon, dm_m, det_dist, det_direc, det_width, pot_mu, pot_sigma;
        Pi0 (double pi0_dist[], int pi0_dist_size, double dm_m, double dp_m, double meson_mass, double epsilon, double life_time, double det_dist,
            double det_direc, double det_width, double pot_mu, double pot_sigma) {
            this->pi0_dist = pi0_dist;
            this->pi0_dist_size = pi0_dist_size;
            this->dp_m = dp_m;
            this->life_time = life_time;
            this->epsilon = epsilon;
            this->dm_m = dm_m;
            this->meson_mass = meson_mass;
            this->det_dist = det_dist;
            this->det_direc = det_direc;
            this->det_width = det_width;
            this->pot_mu = pot_mu;
            this->pot_sigma = pot_sigma;

            int full_size = 4*pi0_dist_size;
            this->ticks = 0;
            this->time = new double[full_size];
            this->energy = new double[full_size];

        }

        void _single_DM (double t, Vector3d pos, Vector4d dm_momentum) {
            Vector3d v = dm_momentum.tail(3) / dm_momentum[0] * c_light;
            double a = v.squaredNorm();
            double b = 2 * v.cwiseProduct(pos).sum();
            double c = pos.squaredNorm() - pow(this->det_dist,2);
            for (int root : {-1, 1}) {
                double t_dm = t_dm_kinematics(a, b, c, root);
                if (t_dm >= 0) {
                    this->time[this->ticks] = t+t_dm;
                    this->energy[this->ticks] = dm_momentum[0];
                    this->ticks++;
                }
            }
        }

        void _generate_single(Vector3d pi0_events) {
            if (this->dp_m > this->meson_mass) return;
            // Vector3d pos(0,0,0);
            double t = random_normal(this->pot_mu * 1e-6, this->pot_sigma * 1e-6);
            double pi_e = this->meson_mass + pi0_events[2];
            double pi_p = sqrt(pow(pi_e,2) - pow(this->meson_mass,2));
            double pi_v = pi_p / pi_e;
            double t_pi = random_exp(8.4e-17 * pi_e / this->meson_mass);

            Vector3d pos = pi_v * polar_to_cartesian(pi0_events.head(2)) * t_pi * c_light;
            t += t_pi;

            //  pi0 to dark photon
            double dp_m = this->dp_m;
            double dp_e = (pow(this->meson_mass,2) + pow(dp_m,2)) / (2*this->meson_mass);
            double dp_p = (pow(this->meson_mass,2) - pow(dp_m,2)) / (2*this->meson_mass);
            double cs = random_uniform(-1, 1);
            double phi = random_uniform(0, 2*PI);

            Vector4d dp_momentum(dp_e, dp_p* sqrt(1-pow(cs,2))*cos(phi), dp_p*sqrt(1-pow(cs,2))*sin(phi), dp_p*cs);
            dp_momentum = lorentz_boost(dp_momentum, - pi_v * polar_to_cartesian(pi0_events.head(2)));
            double t_dp = random_exp((this->life_time*1e-6)*dp_momentum[0]/dp_m);
            Vector3d dp_pos(dp_momentum[1]/dp_momentum[0], dp_momentum[2]/dp_momentum[0], dp_momentum[3]/dp_momentum[0]);
            pos += c_light*t_dp*dp_pos;
            t += t_dp;

            // dark photon to dark matter
            double dm_m = this->dm_m;
            double dm_e = dp_m / 2;
            double dm_p = sqrt(pow(dm_e,2) - pow(dm_m,2));
            double csd = random_uniform(-1, 1);
            double phid = random_uniform(0, 2*PI);

            Vector4d dm_momentum(dm_e, dm_p*sqrt(1-pow(csd,2))*cos(phid), dm_p*sqrt(1-pow(csd,2))*sin(phid), dm_p*csd);
            Vector3d dp_momentum_(-dp_momentum[1]/dp_momentum[0], -dp_momentum[2]/dp_momentum[0], -dp_momentum[3]/dp_momentum[0]);
            dm_momentum = lorentz_boost(dm_momentum, dp_momentum_);

            this->_single_DM(t, pos, dm_momentum); // DM particle 1
            this->_single_DM(t, pos, dp_momentum-dm_momentum); // DM particle 2
        }

        void simulate() {
            for (int i=0; i<this->pi0_dist_size; ++i) {
                Vector3d pi0_events(this->pi0_dist[3*i], this->pi0_dist[3*i+1], this->pi0_dist[3*i+2]);
                this->_generate_single(pi0_events);
            }
        }

        ~Pi0() {
            delete[] this->time;
            delete[] this->energy;
        }

};


class Pim {
    public:
        double* time;
        double* energy;
        int ticks; // the actual size of time, energy
        int sampling_size;
        double dp_m, life_time, dm_m, det_dist, pot_mu, pot_sigma;
        Pim (double dm_m, double dp_m, double life_time, double det_dist, double pot_mu, double pot_sigma, int sampling_size) {
            this->dp_m = dp_m;
            this->life_time = life_time;
            this->dm_m = dm_m;
            this->det_dist = det_dist;
            this->pot_mu = pot_mu;
            this->pot_sigma = pot_sigma;
            this->sampling_size = sampling_size;

            int full_size = 2*sampling_size;
            this->ticks = 0;
            this->time = new double[full_size];
            this->energy = new double[full_size];

        }

        void simulate() {
            double dp_m = this->dp_m;
            double dp_e = ( pow(massofpi + massofp, 2) - pow(massofn, 2) + pow(dp_m, 2)) / (2 * (massofpi + massofp));
            double dp_p = sqrt(pow(dp_e,2) - pow(dp_m,2));
            double dp_v = dp_p / dp_e;
            double gamma = dp_e / dp_m;
            double tau = (this->life_time * 1e-6 * c_light / meter_by_mev) * gamma;

            for (int i = 0; i < this->sampling_size; i++) {
                double tf = random_normal(this->pot_mu * 1e-6 * c_light / meter_by_mev, this->pot_sigma * 1e-6 * c_light / meter_by_mev);
                double t = random_exp(tau);  // life time of each dark photon
                double cs = random_uniform(-1, 1);  // direction of each dark photon

                // in rest frame
                double estar = dp_m / 2;
                double pstar = sqrt(pow(estar,2) - pow(this->dm_m,2));
                double pstarx = pstar * cs;
                double pstary = pstar * sqrt(1 - pow(cs,2));

                // boost to lab frame
                double elab = gamma * (estar + dp_v * pstarx);
                double plabx = gamma * (pstarx + dp_v * estar);
                double plaby = pstary;
                double vx = plabx / elab;
                double vy = plaby / elab;

                double a = pow(vx,2) + pow(vy,2);
                double b = 2 * vx * t * dp_v;
                double cc = pow(dp_v,2) * pow(t,2) - pow(this->det_dist,2);

                for (int root : {-1, 1}) {
                    double t_dm = t_dm_kinematics(a, b, cc, root);
                    if (t_dm > 0) {
                        this->time[this->ticks] = t_dm + t + tf;
                        this->energy[this->ticks] = elab;
                        this->ticks++;
                    }
                }
            }

        }

        ~Pim() {
            delete[] this->time;
            delete[] this->energy;
        }

};



class Brem {
    public:
        double* time;
        double* energy;
        double* weight;
        double* photon_flux;
        int ticks; // the actual size of time, energy
        int photon_flux_size; // the length of photon_flux (the width is always 2)
        int sampling_size;
        bool supp;
        double dp_m, life_time, dm_m, det_dist, pot_mu, pot_sigma;
        Brem (double photon_flux[], int photon_flux_size, double dm_m, double dp_m, double life_time, double det_dist, double pot_mu,
            double pot_sigma, int sampling_size, bool supp) {
            this->photon_flux = photon_flux;
            this->photon_flux_size = photon_flux_size;
            this->dp_m = dp_m;
            this->life_time = life_time;
            this->dm_m = dm_m;
            this->det_dist = det_dist;
            this->pot_mu = pot_mu;
            this->pot_sigma = pot_sigma;
            this->sampling_size = sampling_size;
            this->supp = supp;

            int full_size = 4*sampling_size*photon_flux_size;
            this->ticks = 0;
            this->time = new double[full_size];
            this->energy = new double[full_size];
            this->weight = new double[full_size];
        }

        void _single_DM (double t_i, double pos_z_i, double dp_wgt, Vector4d dm_momentum) {
            // dark matter arrives at detector, assuming azimuthal symmetric
            Vector3d v = dm_momentum.tail(3) / dm_momentum[0] * c_light;
            double a = v.squaredNorm();
            double b = 2*v[2]* pos_z_i;
            double c = pow(pos_z_i, 2) - pow(this->det_dist,2);
            for (int root : {-1, 1}) {
                double t_dm = t_dm_kinematics(a, b, c, root);
                if (t_dm >= 0) {
                    this->time[this->ticks] = t_i+t_dm;
                    this->energy[this->ticks] = dm_momentum[0];
                    this->weight[this->ticks] = dp_wgt;
                    this->ticks++;
                }
            }
        }

        void _generate_single(Vector2d photon_event, int sampling_size) {
            if ( pow(photon_event[0], 2) < pow(this->dp_m,2) ) return;

            // Initiate photon position, energy and momentum.
            double dp_m = this->dp_m;
            double dp_e = photon_event[0];
            double dp_p = sqrt(pow(dp_e,2) - pow(dp_m,2));
            Vector4d dp_momentum(dp_e, 0, 0, dp_p);

            double dm_m = this->dm_m;
            double dm_e = dp_m / 2;
            double dm_p = sqrt(pow(dm_e,2) - pow(dm_m,2));

            // Directional sampling
            double dp_wgt = photon_event[1] / sampling_size;  // Event weight

            if (this->supp) {
                // Brem suppression
                double el_e = 1.0773*dp_e + 13.716; // most likely electron energy that produced this dark photon
                double supp_fact = std::min(1.0, 1154.0 * std::exp(-24.42 * pow(dp_m/el_e, 0.3174)));
                dp_wgt *= supp_fact;
            }

            Vector3d boost_vel(-dp_momentum[1]/dp_momentum[0], -dp_momentum[2]/dp_momentum[0], -dp_momentum[3]/dp_momentum[0]);

            for (int i = 0; i < sampling_size; i++) {
                double t = random_normal(this->pot_mu * 1e-6, this->pot_sigma * 1e-6);
                double t_dp = random_exp(1e-6 * this->life_time * dp_momentum[0] / dp_m);
                t += t_dp;
                double csd = random_uniform(-1, 1);
                double phid = random_uniform(0, 2*PI);
                double pos_z = c_light * t_dp * dp_momentum[3] / dp_momentum[0]; // position is along z by construction

                Vector4d dm_momentum(dm_e, dm_p*sqrt(1-pow(csd,2))*cos(phid), dm_p*sqrt(1-pow(csd,2))*sin(phid), dm_p*csd);
                dm_momentum = lorentz_boost(dm_momentum, boost_vel);

                this->_single_DM(t, pos_z, dp_wgt, dm_momentum); // DM particle 1
                this->_single_DM(t, pos_z, dp_wgt, dp_momentum-dm_momentum); // DM particle 2
            }
        }

        void simulate() {
            for (int i=0; i<this->photon_flux_size; ++i) {
                Vector2d photon_event(this->photon_flux[2*i], this->photon_flux[2*i+1]);
                this->_generate_single(photon_event, this->sampling_size);
            }
        }

        ~Brem() {
            delete[] this->time;
            delete[] this->energy;
            delete[] this->weight;
        }

};


extern "C" {
    int generate_brem(double photon_flux[], int photon_flux_size, double dm_m, double dp_m, double life_time, double det_dist,
            double pot_mu, double pot_sigma, int sampling_size, bool supp, double* time, double* energy, double* weight) {
        Brem brem(photon_flux, photon_flux_size, dm_m, dp_m, life_time, det_dist, pot_mu, pot_sigma, sampling_size, supp);
        brem.simulate();

        int ticks = brem.ticks;
        for (int i = 0; i < brem.ticks; i++) {
            time[i] = brem.time[i];
            energy[i] = brem.energy[i];
            weight[i] = brem.weight[i];
        }

        return ticks;
    }

    int generate_pim(double dm_m, double dp_m, double life_time, double det_dist, double pot_mu, double pot_sigma, int sampling_size,
            double* time, double* energy) {
        Pim pim(dm_m, dp_m, life_time, det_dist, pot_mu, pot_sigma, sampling_size);
        pim.simulate();
        int ticks = pim.ticks;

        for (int i = 0; i < ticks; i++) {
            time[i] = pim.time[i];
            energy[i] = pim.energy[i];
        }
        return ticks;
    }

    int generate_pi0(double pi0_dist[], int pi0_dist_size, double dm_m, double dp_m, double meson_mass, double epsilon, double life_time,
            double det_dist, double det_direc, double det_width, double pot_mu, double pot_sigma, double* time, double* energy) {

        Pi0 pi0(pi0_dist, pi0_dist_size, dm_m, dp_m, meson_mass, epsilon, life_time, det_dist, det_direc, det_width, pot_mu, pot_sigma);
        pi0.simulate();
        int ticks = pi0.ticks;

        ///////////////////////////////////////////
        // LEGACY CODE
        // List time, energy;
        // time.size = ticks;
        // energy.size = ticks;

        // time.values = pi0.time;
        // energy.values = pi0.energy;

        // PyObject obj;
        // obj.time = time;
        // obj.energy = energy;
        // return obj;
        ///////////////////////////////////////////

        for (int i = 0; i < ticks; i++) {
            time[i] = pi0.time[i];
            energy[i] = pi0.energy[i];
        }

        return ticks;
    }

}