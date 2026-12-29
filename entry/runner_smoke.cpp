// Offline integration test. No ROS, DDS, simulator or robot.
#include <unordered_map>
#include "s10_policy_runner.hpp"
int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    S10PolicyRunner r("s10_policy", argv[1]);
    types::RobotBasicState state;
    types::UserCommand cmd{};
    state.base_rpy.setZero();
    state.base_omega.setZero();
    state.base_rot_mat.setIdentity();
    state.joint_vel.setZero(16);
    state.joint_pos.resize(16);
    state.joint_pos << .05f, -.35f, .65f, 0, -.05f, -.35f, .65f, 0, .05f, .35f, -.65f, 0, -.05f, .35f,
        -.65f, 0;
    cmd.forward_vel_scale = 0;
    cmd.side_vel_scale = .10f;
    cmd.turnning_vel_scale = 0;
    r.OnEnter();
    for (int i = 0; i < 260; ++i) {
        const auto a = r.getRobotAction(state, cmd);
        if (!a.goal_joint_pos.allFinite() || !a.goal_joint_vel.allFinite())
            return 3;
        for (int j = 3; j < 16; j += 4)
            if (a.kp[j] != 0)
                return 4;
    }
    return 0;
}
