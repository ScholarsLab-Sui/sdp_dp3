import numpy as np
from scipy.spatial.transform import Rotation as R

def relative_rotation_and_euler(q0_xyzw, q1_xyzw, degrees=False, euler_order='XYZ'):
    """
    计算相对旋转 q_delta = q1 * q0^{-1}，并转为欧拉角（支持 'XYZ', 'ZYX' 等）

    Parameters
    ----------
    q0_xyzw, q1_xyzw : array-like, shape (4,)
        四元数 [x, y, z, w]（ROS convention）
    degrees : bool
        True → 返回角度（°）；False → 弧度（rad）
    euler_order : str
        欧拉角顺序：
          - 'XYZ': intrinsic rotations: roll (X) → pitch (Y) → yaw (Z)
          - 'ZYX': yaw (Z) → pitch (Y) → roll (X) [aerospace]
    
    Returns
    -------
    q_delta_xyzw : np.ndarray, shape (4,)
        相对旋转四元数 [x, y, z, w]
    euler_angles : np.ndarray, shape (3,)
        欧拉角 [α, β, γ] 对应 euler_order 的三个轴：
          - 'XYZ' → [roll, pitch, yaw]
          - 'ZYX' → [yaw, pitch, roll]
    """
    # 构造 Rotation 对象（自动归一化）
    rot0 = R.from_quat(q0_xyzw)  # [x, y, z, w]
    rot1 = R.from_quat(q1_xyzw)

    # 相对旋转：q_delta = q1 * q0^{-1}
    rot_delta = rot1 * rot0.inv()

    q_delta_xyzw = rot_delta.as_quat()  # [x, y, z, w]

    # 转欧拉角（scipy 支持任意顺序，注意：'XYZ' 表示 intrinsic XYZ）
    euler_angles = rot_delta.as_euler(euler_order, degrees=degrees)

    return euler_angles


# 🔍 示例：验证 XYZ 顺序是否正确
if __name__ == "__main__":
    # 构造一个已知的 XYZ 欧拉角：roll=30°, pitch=45°, yaw=60°
    euler_known = [0, 0, 0]  # [roll, pitch, yaw] = [X, Y, Z]
    rot_known = R.from_euler('XYZ', euler_known, degrees=False)
    q1 = rot_known.as_quat()  # [x, y, z, w]

    q0 = [1, 0, 0, 0]  # identity

    euler_delta = relative_rotation_and_euler(
        q0, q1, degrees=False, euler_order='XYZ'
    )

    print("Known Euler (XYZ, deg):", euler_known)
    print("delta Euler (XYZ, deg):", euler_delta)

