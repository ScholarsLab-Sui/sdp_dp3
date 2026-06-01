import torch
import torch.nn.functional as F


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    axis_angle = torch.as_tensor(axis_angle)
    angle = torch.linalg.norm(axis_angle, dim=-1, keepdim=True)
    axis = torch.where(
        angle > 1e-8,
        axis_angle / angle.clamp_min(1e-8),
        torch.zeros_like(axis_angle),
    )
    x, y, z = axis.unbind(dim=-1)
    zeros = torch.zeros_like(x)
    k = torch.stack(
        (
            zeros, -z, y,
            z, zeros, -x,
            -y, x, zeros,
        ),
        dim=-1,
    ).reshape(axis.shape[:-1] + (3, 3))
    eye = torch.eye(3, dtype=axis_angle.dtype, device=axis_angle.device)
    eye = eye.expand(axis.shape[:-1] + (3, 3))
    sin = torch.sin(angle)[..., None]
    cos = torch.cos(angle)[..., None]
    return eye + sin * k + (1.0 - cos) * torch.matmul(k, k)


def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    return matrix[..., :2, :].clone().reshape(matrix.shape[:-2] + (6,))


def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    quaternions = F.normalize(quaternions, dim=-1)
    r, i, j, k = quaternions.unbind(dim=-1)
    two_s = 2.0 / (quaternions * quaternions).sum(dim=-1)
    return torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        dim=-1,
    ).reshape(quaternions.shape[:-1] + (3, 3))


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    m = matrix
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]

    qw = 0.5 * torch.sqrt(torch.clamp(1 + m00 + m11 + m22, min=0))
    qx = 0.5 * torch.sqrt(torch.clamp(1 + m00 - m11 - m22, min=0))
    qy = 0.5 * torch.sqrt(torch.clamp(1 - m00 + m11 - m22, min=0))
    qz = 0.5 * torch.sqrt(torch.clamp(1 - m00 - m11 + m22, min=0))
    qx = torch.copysign(qx, m21 - m12)
    qy = torch.copysign(qy, m02 - m20)
    qz = torch.copysign(qz, m10 - m01)
    return F.normalize(torch.stack((qw, qx, qy, qz), dim=-1), dim=-1)


def matrix_to_axis_angle(matrix: torch.Tensor) -> torch.Tensor:
    quat = matrix_to_quaternion(matrix)
    vector = quat[..., 1:]
    sin_half = torch.linalg.norm(vector, dim=-1, keepdim=True)
    cos_half = quat[..., :1]
    angle = 2.0 * torch.atan2(sin_half, cos_half)
    axis = torch.where(
        sin_half > 1e-8,
        vector / sin_half.clamp_min(1e-8),
        torch.zeros_like(vector),
    )
    return axis * angle


def euler_angles_to_matrix(euler_angles: torch.Tensor, convention: str) -> torch.Tensor:
    if convention != "XYZ":
        raise NotImplementedError("This compatibility layer supports only XYZ Euler angles.")
    x, y, z = euler_angles.unbind(dim=-1)
    cx, cy, cz = torch.cos(x), torch.cos(y), torch.cos(z)
    sx, sy, sz = torch.sin(x), torch.sin(y), torch.sin(z)
    row0 = torch.stack((cy * cz, -cy * sz, sy), dim=-1)
    row1 = torch.stack(
        (cx * sz + cz * sx * sy, cx * cz - sx * sy * sz, -cy * sx),
        dim=-1,
    )
    row2 = torch.stack(
        (sx * sz - cx * cz * sy, cz * sx + cx * sy * sz, cx * cy),
        dim=-1,
    )
    return torch.stack((row0, row1, row2), dim=-2)

