import h5py
import os

# 数据路径
data_dir = "/hard_data/user_dataset/huangliqi_dataset/rdt_franka_fr3/Stack_Cube_2/hdf5"
output_file = "/hard_data/user_dataset/huangliqi_dataset/rdt_franka_fr3/Stack_Cube_2/merged_trajectories.hdf5"
    
# 创建输出文件
with h5py.File(output_file, 'w') as h5out:
    for i in range(50):  # episode_0 到 episode_49
        episode_file = os.path.join(data_dir, f"episode_{i}.hdf5")
        group_name = f"traj_{i}"
        with h5py.File(episode_file, 'r') as h5in:
            # 在输出文件中创建一级group
            grp = h5out.create_group(group_name)
            
            # 复制 action
            h5in.copy('action', grp)
            
            # 创建 observations group
            obs_grp = grp.create_group('observations')
            
            # 复制 qpos 和 qvel
            h5in.copy('observations/qpos', obs_grp)
            h5in.copy('observations/qvel', obs_grp)
            
            # 创建 images group
            images_grp = obs_grp.create_group('images')
            h5in.copy('observations/images/front', images_grp)
            h5in.copy('observations/images/wrist', images_grp)

print(f"合并完成，保存到 {output_file}")
