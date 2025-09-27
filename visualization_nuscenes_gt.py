import os
import pickle
import argparse
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import shutil
import matplotlib.gridspec as gridspec
from matplotlib import image as mpimg
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection
from pyquaternion import Quaternion
import json
import cv2

from nuscenes.nuscenes import NuScenes
from mmdet.datasets.pipelines import to_tensor
from nuscenes.utils.data_classes import LidarPointCloud, Box
from nuscenes.eval.common.data_classes import EvalBoxes, EvalBox
from nuscenes.eval.detection.utils import category_to_detection_name
from nuscenes.utils.geometry_utils import view_points, box_in_image, BoxVisibility

import sys
sys.path.append('')
from projects.mmdet3d_plugin.core.bbox.structures.nuscenes_box import CustomNuscenesBox, CustomDetectionBox, color_map
from projects.mmdet3d_plugin.datasets.nuscenes_vad_dataset import VectorizedLocalMap, LiDARInstanceLines


map_classes = ['divider', 'ped_crossing', 'boundary']

agent_classes = ['car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                 'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone']



def obtain_sensor2top(nusc,
                      sensor_token,
                      l2e_t,
                      l2e_r_mat,
                      e2g_t,
                      e2g_r_mat,
                      sensor_type='lidar'):
    """Obtain the info with RT matric from general sensor to Top LiDAR.

    Args:
        nusc (class): Dataset class in the nuScenes dataset.
        sensor_token (str): Sample data token corresponding to the
            specific sensor type.
        l2e_t (np.ndarray): Translation from lidar to ego in shape (1, 3).
        l2e_r_mat (np.ndarray): Rotation matrix from lidar to ego
            in shape (3, 3).
        e2g_t (np.ndarray): Translation from ego to global in shape (1, 3).
        e2g_r_mat (np.ndarray): Rotation matrix from ego to global
            in shape (3, 3).
        sensor_type (str): Sensor to calibrate. Default: 'lidar'.

    Returns:
        sweep (dict): Sweep information after transformation.
    """
    sd_rec = nusc.get('sample_data', sensor_token)
    cs_record = nusc.get('calibrated_sensor',
                         sd_rec['calibrated_sensor_token'])
    pose_record = nusc.get('ego_pose', sd_rec['ego_pose_token'])
    data_path = str(nusc.get_sample_data_path(sd_rec['token']))
    if os.getcwd() in data_path:  # path from lyftdataset is absolute path
        data_path = data_path.split(f'{os.getcwd()}/')[-1]  # relative path
    sweep = {
        'data_path': data_path,
        'type': sensor_type,
        'sample_data_token': sd_rec['token'],
        'sensor2ego_translation': cs_record['translation'],
        'sensor2ego_rotation': cs_record['rotation'],
        'ego2global_translation': pose_record['translation'],
        'ego2global_rotation': pose_record['rotation'],
        'timestamp': sd_rec['timestamp']
    }

    l2e_r_s = sweep['sensor2ego_rotation']
    l2e_t_s = sweep['sensor2ego_translation']
    e2g_r_s = sweep['ego2global_rotation']
    e2g_t_s = sweep['ego2global_translation']

    # obtain the RT from sensor to Top LiDAR
    # sweep->ego->global->ego'->lidar
    l2e_r_s_mat = Quaternion(l2e_r_s).rotation_matrix
    e2g_r_s_mat = Quaternion(e2g_r_s).rotation_matrix
    R = (l2e_r_s_mat.T @ e2g_r_s_mat.T) @ (
        np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T)
    T = (l2e_t_s @ e2g_r_s_mat.T + e2g_t_s) @ (
        np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T)
    T -= e2g_t @ (np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T
                  ) + l2e_t @ np.linalg.inv(l2e_r_mat).T
    sensor2lidar_rotation = R.T  # points @ R.T + T
    sensor2lidar_translation = T

    return sensor2lidar_rotation, sensor2lidar_translation

def VisTrajectoryInCam(traj, 
             lidar_cs_record, 
             lidar_pose_record, 
             camera_intrinsic, 
             sample_data_token,
             nusc,
             ax,
             cmap,
             cam = "CAM_FRONT",
             color='blue', 
             label=None):
    traj = np.concatenate((
        traj[:, [0]],
        traj[:, [1]],
        -1.0*np.ones((traj.shape[0], 1)),
        np.ones((traj.shape[0], 1)),
    ), axis=1)
    # add the start point in lcf
    traj = np.concatenate((np.zeros((1, traj.shape[1])), traj), axis=0)
    # traj[0, :2] = 2*traj[1, :2] - traj[2, :2]
    traj[0, 0] = 0.3
    traj[0, 2] = -1.0
    traj[0, 3] = 1.0

    l2e_r = lidar_cs_record['rotation']
    l2e_t = lidar_cs_record['translation']
    e2g_r = lidar_pose_record['rotation']
    e2g_t = lidar_pose_record['translation']
    l2e_r_mat = Quaternion(l2e_r).rotation_matrix
    e2g_r_mat = Quaternion(e2g_r).rotation_matrix
    s2l_r, s2l_t = obtain_sensor2top(nusc, sample_data_token, l2e_t, l2e_r_mat, e2g_t, e2g_r_mat, cam)
    # obtain lidar to image transformation matrix
    lidar2cam_r = np.linalg.inv(s2l_r)
    lidar2cam_t = s2l_t @ lidar2cam_r.T
    lidar2cam_rt = np.eye(4)
    lidar2cam_rt[:3, :3] = lidar2cam_r.T
    lidar2cam_rt[3, :3] = -lidar2cam_t
    viewpad = np.eye(4)
    viewpad[:camera_intrinsic.shape[0], :camera_intrinsic.shape[1]] = camera_intrinsic
    lidar2img_rt = (viewpad @ lidar2cam_rt.T)
    traj = lidar2img_rt @ traj.T
    traj = traj[0:2, ...] / np.maximum(
        traj[2:3, ...], np.ones_like(traj[2:3, ...]) * 1e-5)
    traj = traj.T
    traj = np.stack((traj[:-1], traj[1:]), axis=1)

    plan_vecs = None
    for i in range(traj.shape[0]):
        plan_vec_i = traj[i]
        x_linspace = np.linspace(plan_vec_i[0, 0], plan_vec_i[1, 0], 51)
        y_linspace = np.linspace(plan_vec_i[0, 1], plan_vec_i[1, 1], 51)
        xy = np.stack((x_linspace, y_linspace), axis=1)
        xy = np.stack((xy[:-1], xy[1:]), axis=1)
        if plan_vecs is None:
            plan_vecs = xy
        else:
            plan_vecs = np.concatenate((plan_vecs, xy), axis=0)

    y = np.sin(np.linspace(1/2*np.pi, 3/2*np.pi, 301))
    colors = color_map(y[:-1], cmap)
    line_segments = LineCollection(plan_vecs, colors=colors, linewidths=2, linestyles='solid', cmap=cmap)
    # line_segments = LineCollection(plan_vecs, cmap=cmap, array=np.linspace(0,1,len(plan_vecs)))
    ax.add_collection(line_segments)
    
def project_traj_to_img(traj, 
                        lidar_cs_record, 
                        lidar_pose_record, 
                        camera_intrinsic, 
                        sample_data_token,
                        nusc,
                        cam="CAM_FRONT"):
    """
    把轨迹从 LIDAR/BEV 投影到相机像素坐标系
    Args:
        traj: (N, 3) 轨迹点 (x, y, z)
        lidar_cs_record: nuScenes calibrated sensor record of LIDAR_TOP
        lidar_pose_record: nuScenes ego pose record of LIDAR_TOP
        camera_intrinsic: (3, 3) 相机内参
        sample_data_token: 相机 sample_data token
        nusc: nuScenes 数据集对象
        cam: 相机名称 (默认 CAM_FRONT)
    Returns:
        traj_img: (N, 2) 投影到相机像素坐标系的点
    """
    # 1. 构造齐次轨迹点
    traj_homo = np.concatenate((
        traj[:, [0]],
        traj[:, [1]],
        -1.0 * np.ones((traj.shape[0], 1)),  # z = -1 (假设在车前方平面)
        np.ones((traj.shape[0], 1))          # 齐次坐标
    ), axis=1)

    # 2. 添加起点（hack: 让轨迹更自然）
    traj_homo = np.concatenate((np.zeros((1, traj_homo.shape[1])), traj_homo), axis=0)
    traj_homo[0, 0] = 0.3
    traj_homo[0, 2] = -1.0
    traj_homo[0, 3] = 1.0

    # 3. 获取变换矩阵
    l2e_r = lidar_cs_record['rotation']
    l2e_t = lidar_cs_record['translation']
    e2g_r = lidar_pose_record['rotation']
    e2g_t = lidar_pose_record['translation']
    l2e_r_mat = Quaternion(l2e_r).rotation_matrix
    e2g_r_mat = Quaternion(e2g_r).rotation_matrix

    # sensor → lidar 的变换
    s2l_r, s2l_t = obtain_sensor2top(
        nusc, sample_data_token, l2e_t, l2e_r_mat, e2g_t, e2g_r_mat, cam
    )

    # lidar → camera
    lidar2cam_r = np.linalg.inv(s2l_r)
    lidar2cam_t = s2l_t @ lidar2cam_r.T

    # 齐次变换矩阵
    lidar2cam_rt = np.eye(4)
    lidar2cam_rt[:3, :3] = lidar2cam_r.T
    lidar2cam_rt[3, :3] = -lidar2cam_t

    # 相机内参扩展
    viewpad = np.eye(4)
    viewpad[:camera_intrinsic.shape[0], :camera_intrinsic.shape[1]] = camera_intrinsic

    # lidar → img
    lidar2img_rt = viewpad @ lidar2cam_rt.T

    # 4. 投影
    traj_img = lidar2img_rt @ traj_homo.T
    traj_img = traj_img[0:2, ...] / np.maximum(
        traj_img[2:3, ...], np.ones_like(traj_img[2:3, ...]) * 1e-5
    )
    traj_img = traj_img.T  # (N, 2)

    return traj_img

def draw_traj_on_img(img, traj_2d, color=(0, 255, 0), thickness=2):
    """
    在图像上绘制 2D 轨迹
    img: 原始图像 (H, W, 3)
    traj_2d: (N, 2) 的像素坐标轨迹
    """
    img_draw = img.copy()
    for i in range(len(traj_2d) - 1):
        p1 = tuple(traj_2d[i].astype(int))
        p2 = tuple(traj_2d[i + 1].astype(int))
        cv2.line(img_draw, p1, p2, color, thickness)
    return img_draw

def default_serializer(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

def get_sample_token(data, scene_token, frame_idx):
    for info in data['infos']:
        if info['scene_token'] == scene_token and info['frame_idx'] == frame_idx:
            sample_token = info['token']
            return sample_token
    return None

def get_camera(scene_token, frame_idx, root_path, prepared_data, cam_key, cam_info_key):
    # Load the prepared data 
    data = prepared_data
    #print("target scene token:" + str(scene_token) + "  " + "target frame idx:" + str(frame_idx))
    # Look for the specified scene_token and frame_idx
    for info in data['infos']:
        #print(info['scene_token'] )
        if info['scene_token'] == scene_token and info['frame_idx'] == frame_idx:
            cam_path = info['cams'][cam_key]['data_path']
            full_path  = os.path.join(root_path, cam_path)  # Full path to the source file
            #print(full_path)
            # with open("vis_info.json", "w", encoding="utf-8") as f:
            #     json.dump(info, f, ensure_ascii=False, indent=4, default=default_serializer)
            #     print(f"保存成功")
            return {
                    "full_path": full_path,
                    "sensor2ego_translation": info['cams'][cam_info_key]['sensor2ego_translation'],
                    "sensor2ego_rotation": info['cams'][cam_info_key]['sensor2ego_rotation'],
                    "sensor_ego2global_translation": info['cams'][cam_info_key]['ego2global_translation'],
                    "sensor_ego2global_rotation": info['cams'][cam_info_key]['ego2global_rotation'],
                    "sensor2lidar_translation": info['cams'][cam_info_key]['sensor2lidar_translation'],
                    "sensor2lidar_rotation": info['cams'][cam_info_key]['sensor2lidar_rotation'],
                    "cam_intrinsic": info['cams'][cam_info_key]['cam_intrinsic'],
                    "sensor_timestamp": info['cams'][cam_info_key]['timestamp'],
                    "sample_token": info['token'],
                    "lidar2ego_translation": info['lidar2ego_translation'],
                    "lidar2ego_rotation": info['lidar2ego_rotation'],
                    "ego2global_translation": info["ego2global_translation"],
                    "ego2global_rotation": info['ego2global_rotation'],
                    "timestamp": info['timestamp']
                }

    raise ValueError("未找到指定的 scene_token 和 frame_idx")


def visualize_l2_norm(bev_feat):
    heatmap = np.linalg.norm(bev_feat, axis=2)
    plt.imshow(heatmap, cmap='hot')
    plt.title("L2 Norm Heatmap")
    plt.colorbar()
    plt.savefig("bev_l2_norm.png", dpi=300, bbox_inches='tight')
    plt.clf()

def normalize_angle(angle):
    """Normalize angle to the range [-pi, pi)."""
    return np.arctan2(np.sin(angle), np.cos(angle))


def convert_lidar_yaw_to_mathematical_yaw(lidar_yaw):
    """Convert LiDAR yaw to standard mathematical yaw."""
    return normalize_angle(np.pi / 2 - lidar_yaw)

origin_yaw = convert_lidar_yaw_to_mathematical_yaw(0)

def draw_gt(
    map_colors,agent_colors,
    map_gt_lines, map_gt_labels, agent_gt_bboxes, agent_gt_labels,
    ego_plan_results, ego_plan_gt,
    ax
    ):
    # Plot map GT lines
    for line, label in zip(map_gt_lines, map_gt_labels):
        x, y = line[:, 0], line[:, 1]
        ax.plot(x, y, color=map_colors[label], linewidth=1.0, label=map_classes[label] if map_classes[label] not in ax.get_legend_handles_labels()[1] else "")

    # Plot agents' rotated bounding boxes
    for box, label in zip(agent_gt_bboxes, agent_gt_labels):
        x_center, y_center, _, x_size, y_size, _, lidar_yaw = box[:7]
        
        corners = np.array([
            [-x_size / 2, -y_size / 2],
            [x_size / 2, -y_size / 2],
            [x_size / 2, y_size / 2],
            [-x_size / 2, y_size / 2]
        ])
        
        rotation_matrix = np.array([
            [np.cos(lidar_yaw - np.pi/2), -np.sin(lidar_yaw - np.pi/2)],
            [np.sin(lidar_yaw - np.pi/2), np.cos(lidar_yaw - np.pi/2)]
        ])
        
        rotated_corners = np.dot(corners, rotation_matrix.T) + np.array([x_center, y_center])
        
        polygon = plt.Polygon(rotated_corners, closed=True, fill=None, edgecolor=agent_colors[label], linewidth=1.5, label=agent_classes[label] if agent_classes[label] not in ax.get_legend_handles_labels()[1] else "")
        ax.add_patch(polygon)
        
        arrow_dx = 1.5 * np.cos(lidar_yaw)
        arrow_dy = 1.5 * np.sin(lidar_yaw)
        ax.arrow(x_center, y_center, arrow_dx, arrow_dy, head_width=0.4, head_length=0.6, fc=agent_colors[label], ec=agent_colors[label])

    # Plot ego car bounding box
    ego_width, ego_height = 2.0, 4.0
    ego_box = Rectangle((-ego_width / 2, -ego_height / 2), ego_width, ego_height, linewidth=2, edgecolor='black', facecolor='none', label="Ego Car")
    ax.add_patch(ego_box)
    
    # draw ego trajectory
    ego_trajectory1 = np.vstack(([0, 0], ego_plan_results[0]))
    ego_x, ego_y = ego_trajectory1[:, 0], ego_trajectory1[:, 1]
    ax.plot(ego_x, ego_y, color='black', linestyle='-', linewidth=2, label="Pred Trajectory1")

    ego_trajectory2 = np.vstack(([0, 0], ego_plan_results[1]))
    ego_x, ego_y = ego_trajectory2[:, 0], ego_trajectory2[:, 1]
    ax.plot(ego_x, ego_y, color='yellow', linestyle='-', linewidth=2, label="Pred Trajectory2")
    
    gt_trajectory = np.cumsum(np.vstack(([0, 0], ego_plan_gt)), axis=0)  # Include (0, 0) as start point
    ego_x, ego_y = gt_trajectory[:, 0], gt_trajectory[:, 1]
    ax.plot(ego_x, ego_y, color='red', linestyle='-', linewidth=2, label="GT Trajectory")


def bev_to_world(x_bevfeature, y_bevfeature, x_bev_feature_range, y_bev_feature_range, x_range=(-15,15), y_range=(30,-30)):
    x_world = x_bevfeature * (x_range[1] - x_range[0]) / x_bev_feature_range + x_range[0]
    y_world = y_bevfeature * (y_range[1] - y_range[0]) / y_bev_feature_range + y_range[0]
    return x_world, y_world

def visualize_with_corrected_yaw(nusc,
                                 map_gt_lines, map_gt_labels, map_classes, agent_gt_bboxes, agent_gt_labels, agent_classes, 
                                 ego_plan_results, ego_plan_gt, 
                                 scene_token, frame_idx, root_path, prepared_data, val_data_frame_idx,
                                #  lidar_sd_record, lidar_cs_record, lidar_pose_record,
                                 save_path, 
                                 x_range=(-15,15), y_range=(30,-30)):
    """
    Visualization of map lines, agents with rotated bounding boxes, and ego trajectory.
    Corrects the yaw from LiDAR coordinate system to standard x-y plane.
    
    在同一幅图中叠加 L2 Norm Heatmap 和 BEV query最大位置点。
    叠加 地图线条 和 agent包围盒。

    Args:
        map_gt_lines (List[np.ndarray]): [num_lines, 2] Map line instances.
        map_gt_labels (np.ndarray): Line type labels [num_lines], indices of `map_classes`.
        map_classes (list): List of line class names.
        agent_gt_bboxes (np.ndarray): Agent 3D bounding boxes tensor [num_agent, box_dim].
        agent_gt_labels (np.ndarray): Agent type labels [num_agent], indices of `agent_classes`.
        agent_classes (list): List of agent class names.
    """
    map_colors = ['blue', 'green', 'red']
    agent_colors = ['cyan', 'orange', 'purple', 'yellow', 'brown', 'pink', 'lime', 'magenta', 'gray', 'red']
    cam_keys = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
            'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']

    fig = plt.figure(figsize=(10, 3), dpi=100)
    gs = fig.add_gridspec(1, 3, width_ratios=[6, 1.5, 1.5])
    # 设置图像间间距为0
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)
    
    # BEV 图（中间）
    ax_bev = fig.add_subplot(gs[0, 1])
    ax_bev.axis('off')
    ax_bev.set_xlim(x_range)
    ax_bev.set_ylim(y_range[::-1])
    ax_bev.set_aspect('equal')
    
    ############################################################### Draw GT Map  ###############################################################
    # sample_token = cam_info_tmp['sample_token']
    
    print(val_data_frame_idx)
    # plan_cmd0 = np.argmax(ego_plan_results[0]['bbox_results'][sample_token][1][0,0,0])
    plan_traj0 = ego_plan_results[0]['bbox_results'][val_data_frame_idx]["metric_results"]["ego_fut_preds"]
    plan_traj0[abs(plan_traj0) < 0.01] = 0.0
    plan_traj0 = plan_traj0.cumsum(axis=0)
    
    # plan_cmd1 = np.argmax(ego_plan_results[1]['bbox_results'][sample_token][1][0,0,0])
    plan_traj1 = ego_plan_results[1]['bbox_results'][val_data_frame_idx]["metric_results"]["ego_fut_preds"]
    plan_traj1[abs(plan_traj1) < 0.01] = 0.0
    plan_traj1 = plan_traj1.cumsum(axis=0)
    
    ego_plan_results = [plan_traj0, plan_traj1]
    
    draw_gt(
        map_colors,agent_colors,
        map_gt_lines, map_gt_labels, agent_gt_bboxes, agent_gt_labels,
        ego_plan_results, ego_plan_gt,
        ax_bev
    )
    
    ################################################################ Get Camera Img #########################################################
    # 获取 camera 图像
    images = []
    labels = []
    cam_info_tmp = {}  # cache CAM_FRONT params
    for cam_key in cam_keys:
        cam_info_tmp = get_camera(scene_token, frame_idx, root_path, prepared_data, cam_key, "CAM_FRONT")
        img = mpimg.imread(cam_info_tmp["full_path"])
        
        if cam_key == "CAM_FRONT":
            # --- 投影轨迹到像素坐标 ---
            sample_token = cam_info_tmp['sample_token']
            camera_intrinsic = cam_info_tmp['cam_intrinsic']

            sample = nusc.get('sample', sample_token)
            sample_data_token = sample['data']["CAM_FRONT"]
            sd_record = nusc.get('sample_data', sample_data_token)
            lidar_sd_record =  nusc.get('sample_data', sample['data']['LIDAR_TOP'])
            lidar_cs_record = nusc.get('calibrated_sensor', lidar_sd_record['calibrated_sensor_token'])
            lidar_pose_record = nusc.get('ego_pose', lidar_sd_record['ego_pose_token'])

            cmaps = ['winter', 'autumn', 'spring', 'plasma']
            traj_2d = project_traj_to_img(plan_traj0[:, :3], lidar_cs_record, lidar_pose_record, 
                                        cam_info_tmp["cam_intrinsic"], sample_data_token, nusc)
            
            # --- 在图像上绘制轨迹 ---
            img = draw_traj_on_img(img, traj_2d, color=(0,255,0), thickness=2)
            
        images.append(img)
        labels.append(cam_key.replace('CAM_', ''))

    # 2. 拼接 2×3 图
    row_images = []
    for i in range(2):
        row_images.append(np.hstack(images[i * 3:(i + 1) * 3]))
    merged_image = np.vstack(row_images)

    # 添加标签
    h, w, _ = merged_image.shape
    img_h, img_w, _ = images[0].shape
    
    # 左侧拼接图像
    ax_imgs = fig.add_subplot(gs[0, 0])
    ax_imgs.imshow(merged_image, aspect='auto')
    ax_imgs.axis('off')
    
    # ax_front = fig.add_subplot(gs[0, 2])  # 占右边最后一个格子
    # front_img = mpimg.imread(get_camera(scene_token, frame_idx, root_path, prepared_data, "CAM_FRONT", "CAM_FRONT")["full_path"])
    # ax_front.imshow(front_img)
    # ax_front.axis('off')
    # ax_front.set_title("CAM_FRONT", fontsize=8, color="white",
    #                 bbox=dict(facecolor='black', alpha=0.5, pad=1, edgecolor='none'))

    for i, label in enumerate(labels):
        row = i // 3
        col = i % 3
        x = col * img_w + 5      # 左上角偏右一点（5 像素）
        y = row * img_h + 15     # 上移一点放进图像内（15 像素）

        ax_imgs.text(x, y, label,
                    fontsize=8,
                    ha='left',
                    va='top',
                    color='white',
                    bbox=dict(facecolor='black', alpha=0.5, pad=1, edgecolor='none')) 
    ############################################################### Get Camera Img #########################################################

    ############################################################### Draw Trajectory #############################################################
    
    # sample_token = cam_info_tmp['sample_token']
    # camera_intrinsic = cam_info_tmp['cam_intrinsic']
    
    # sample = nusc.get('sample', sample_token)
    # sample_data_token = sample['data']["CAM_FRONT"]
    # sd_record = nusc.get('sample_data', sample_data_token)
    # lidar_sd_record =  nusc.get('sample_data', sample['data']['LIDAR_TOP'])
    # lidar_cs_record = nusc.get('calibrated_sensor', lidar_sd_record['calibrated_sensor_token'])
    # lidar_pose_record = nusc.get('ego_pose', lidar_sd_record['ego_pose_token'])
    
    # cmaps = ['winter', 'autumn', 'spring', 'plasma']
    
    # line1 = VisTrajectoryInCam(ego_plan_gt[:, :3],                                     
    #                 lidar_cs_record, 
    #                 lidar_pose_record, 
    #                 camera_intrinsic, 
    #                 sample_data_token,
    #                 nusc,
    #                 ax_front,
    #                 cmaps[0],
    #                 color='autumn', 
    #                 label='GT')

        
    # line2 = VisTrajectoryInCam(ego_plan_result[:, :3],                                     
    #                 lidar_cs_record, 
    #                 lidar_pose_record, 
    #                 camera_intrinsic, 
    #                 sample_data_token,
    #                 nusc,
    #                 ax_front,
    #                 cmaps[1],
    #                 color='autumn', 
    #                 label='SSR Plan')

    # # 设置图例
    # legend_lines = [line1, line2]
    # legend_labels = ['GT', 'SSR Plan']
    # ax_front.legend(legend_lines, legend_labels, loc='lower right', fontsize=8)
        
    
    ############################################# Save Fig ###########################################################
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize and save ground truth data.")
    parser.add_argument(
        '--project_root_path', 
        type=str, 
        default='/opt/nvme0/pengyh/DriveWithTwoMind/projects/world-model-RL/SSR',
        help='The directory to save the visualization data.'
    )
    parser.add_argument(
        '--model_result_data_directory', 
        type=str, 
        default='/opt/nvme1/zhengxj/projects/world-model-RL-store/SSR/vis_data',
        help='The directory containing the data to visualize.'
    )
    parser.add_argument(
        '--save_result_directory', 
        type=str, 
        default='/opt/nvme1/zhengxj/projects/world-model-RL-store/SSR/vis/figs_gt',
        help='The directory to save the visualization data.'
    )
    parser.add_argument(
        '--nuscenes_gt_data_relative_path', 
        type=str, 
        default='/data/nuscenes/vad_nuscenes_infos_temporal_val.pkl',
        help='The directory to save the visualization data.'
    )
    parser.add_argument(
        '--bev_x_range', 
        type=int, 
        default=15,
        help='The directory to save the visualization data.'
    )
    parser.add_argument(
        '--bev_y_range', 
        type=int, 
        default=30,
        help='The directory to save the visualization data.'
    )
    return parser.parse_args()

def main():
    args = parse_args()
    root_path = args.project_root_path
    model_result_data_directory = args.model_result_data_directory
    save_result_directory = args.save_result_directory
    nuscenes_gt_data_relative_path = args.nuscenes_gt_data_relative_path
    bev_x_range = (-args.bev_x_range, args.bev_x_range)
    bev_y_range = (args.bev_y_range, -args.bev_y_range)
    
    nusc = NuScenes(version='v1.0-trainval', dataroot='./data/nuscenes', verbose=True)
    
    # Ensure the save directory exists
    os.makedirs(save_result_directory, exist_ok=True)
    file_path = os.path.join(root_path, nuscenes_gt_data_relative_path)
    with open(file_path, 'rb') as f:
        prepared_data = pickle.load(f)

    val_data_frame_idx = 0
    # Iterate over all files in the data_directory
    for file_name in tqdm(os.listdir(model_result_data_directory), desc="Processing files"):
        #file_name = "scene_0ac05652a4c44374998be876ba5cd6fd+frame_1.pkl"
        #file_name = "scene_9d1307e95c524ca4a51e03087bd57c29+frame_37.pkl"
        if file_name.endswith('.pkl'):
            # Construct full file path, nuscenes GT data
            file_path = os.path.join(model_result_data_directory, file_name)
            # Load the pickle file
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            '''
            data keys:
                current_bev_embed
                world_model_pred_bev_embed
                current_selected_attention_map
                predict_selected_attention_map
                agent_gt_bboxes
                agent_gt_labels
                map_gt_lines
                map_gt_labels
                pred_trajectory
                gt_command
                gt_trajectory
            '''
            # Extract necessary gt_data
            map_gt_lines = data['map_gt_lines']
            map_gt_labels = data['map_gt_labels']
            agent_gt_bboxes = data['agent_gt_bboxes']
            agent_gt_labels = data['agent_gt_labels']

            # Generate the save path for the image
            save_path = os.path.join(
                save_result_directory, 
                file_name.replace('.pkl', '.png')
            )
            
            # ego_gt_cmd = data['gt_command']
            # ego_plan_result = data['pred_trajectory'][ego_gt_cmd == 1][0]
            ego_plan_gt = data['gt_trajectory']
            
            with open("/opt/nvme0/zhengxj/projects/LAW/work_dirs/law/epoch_12_eval_each_epoch/result.pkl", 'rb') as f:
                ego_plan_result1 = pickle.load(f)
            with open("/opt/nvme0/zhengxj/projects/LAW-RL/work_dirs/law/step_aware_actor_critic+rl_use_bc_0.005+diagonal_cov+min_std_0.2+compete_relative_scorer/result.pkl", 'rb') as f:
                ego_plan_result2 = pickle.load(f)
            with open("/opt/nvme0/pengyh/DriveWithTwoMind/projects/world-model-RL/SSR/data/nuscenes/vad_nuscenes_infos_temporal_val.pkl", 'rb') as f:
                val_pkl_data = pickle.load(f)
                
            ego_plan_results = [ego_plan_result1, ego_plan_result2]
            #print("pred_trajectory shape:", ego_plan_result.shape)

            file_name_ex = file_name.split('.')[0]
            scene_token = file_name_ex.split('+')[0].replace('scene_', '')
            frame_idx = int(file_name_ex.split('+')[1].replace('frame_', ''))
            
            this_sample_token = get_sample_token(prepared_data, scene_token, frame_idx)
            
            val_scene_token = val_pkl_data['infos'][val_data_frame_idx]["scene_token"]
            val_frame_idx = val_pkl_data['infos'][val_data_frame_idx]["frame_idx"]
            val_sample_token = get_sample_token(prepared_data, val_scene_token, val_frame_idx)
            
            if this_sample_token != val_sample_token:
                continue

            
            # Call the visualization function
            visualize_with_corrected_yaw(
                nusc,
                map_gt_lines, map_gt_labels, map_classes, 
                agent_gt_bboxes, agent_gt_labels, agent_classes, 
                ego_plan_results, ego_plan_gt,
                scene_token, frame_idx, root_path, prepared_data, val_data_frame_idx,
                save_path,
                x_range=bev_x_range,
                y_range=bev_y_range
            )
            val_data_frame_idx += 1
    
            

if __name__ == "__main__":
    main()